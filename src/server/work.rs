//! One engine owner, one pending GPU job per admitted request. CPU preparation and
//! audit work stay on blocking workers. A long document rejoins the FIFO per chunk.
use super::{
    ApiError, AppState, BuiltPrompt, DecisionEngine, DecisionResult, MAX_CONCURRENT_REQUESTS,
};
use crate::engine::Scaling;
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, VecDeque},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{sync_channel, SyncSender},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

struct Job {
    prompts: Vec<BuiltPrompt>,
    cancelled: Arc<AtomicBool>,
    reply: SyncSender<Reply>,
}
struct Reply {
    started: Instant,
    elapsed: Duration,
    results: anyhow::Result<Vec<DecisionResult>>,
}

pub(super) struct Queue {
    tx: SyncSender<Job>,
    healthy: Arc<AtomicBool>,
    scaling: Scaling,
    pub(super) pack: bool,
}

struct OnDrop(Arc<AtomicBool>, bool);
impl Drop for OnDrop {
    fn drop(&mut self) {
        self.0.store(self.1, Ordering::Release);
    }
}

impl Queue {
    pub(super) fn start(mut engine: DecisionEngine) -> std::io::Result<Self> {
        Self::with_runner(engine.scaling(), engine.pack, move |refs| {
            engine.run_built_prompts_batch(refs)
        })
    }

    fn with_runner(
        scaling: Scaling,
        pack: bool,
        mut run: impl FnMut(&[&BuiltPrompt]) -> anyhow::Result<Vec<DecisionResult>> + Send + 'static,
    ) -> std::io::Result<Self> {
        let (tx, rx) = sync_channel::<Job>(MAX_CONCURRENT_REQUESTS);
        let healthy = Arc::new(AtomicBool::new(true));
        let status = healthy.clone();
        std::thread::Builder::new()
            .name("guard-inference".into())
            .spawn(move || {
                let _offline = OnDrop(status.clone(), false);
                for job in rx {
                    if job.cancelled.load(Ordering::Acquire) {
                        continue;
                    }
                    let refs: Vec<_> = job.prompts.iter().collect();
                    let started = Instant::now();
                    let results = run(&refs);
                    status.store(results.is_ok(), Ordering::Release);
                    let _ = job.reply.send(Reply {
                        started,
                        elapsed: started.elapsed(),
                        results,
                    });
                }
            })?;
        Ok(Self {
            tx,
            healthy,
            scaling,
            pack,
        })
    }

    pub(super) fn healthy(&self) -> bool {
        self.healthy.load(Ordering::Acquire)
    }
    pub(super) fn scaling(&self) -> Scaling {
        self.scaling
    }
}

#[derive(Default, Clone, Copy)]
struct Sample {
    wall: Duration,
    queue: Duration,
    inference: Duration,
    readout: Duration,
    audit: Duration,
}
impl Sample {
    fn preparation(&self) -> Duration {
        self.wall
            .saturating_sub(self.queue + self.inference + self.readout + self.audit)
    }
}

#[derive(Default, Clone)]
struct Route {
    requests: u64,
    errors: u64,
    items: u64,
    wall: Duration,
    recent: VecDeque<Sample>,
}

#[derive(Default)]
pub(super) struct Metrics(Mutex<BTreeMap<&'static str, Route>>);

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}
fn percentiles(values: impl Iterator<Item = Duration>) -> Value {
    let mut samples: Vec<_> = values.collect();
    if samples.is_empty() {
        return Value::Null;
    }
    samples.sort_unstable();
    let at = |p: usize| ms(samples[(samples.len() * p).div_ceil(100) - 1]);
    json!({"p50":at(50),"p95":at(95),"p99":at(99)})
}

impl Metrics {
    fn record(&self, route: &'static str, items: usize, success: bool, sample: Sample) {
        let mut stats = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let r = stats.entry(route).or_default();
        r.requests += 1;
        if !success {
            r.errors += 1;
            return;
        }
        r.items += items as u64;
        r.wall += sample.wall;
        if r.recent.len() == 2048 {
            r.recent.pop_front();
        }
        r.recent.push_back(sample);
    }
    pub(super) fn totals(&self) -> (u64, f64) {
        let routes = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let requests = routes.values().map(|r| r.requests).sum();
        let completed: u64 = routes.values().map(|r| r.requests - r.errors).sum();
        let wall: Duration = routes.values().map(|r| r.wall).sum();
        (requests, ms(wall) / completed.max(1) as f64)
    }
    pub(super) fn routes(&self, uptime: Duration) -> Value {
        let mut stats = json!({});
        // Sort the rolling windows outside the request path's lock.
        let snapshot = self.0.lock().unwrap_or_else(|e| e.into_inner()).clone();
        for (name, r) in snapshot {
            let quantiles = |f: fn(&Sample) -> Duration| percentiles(r.recent.iter().map(f));
            stats[name] = json!({"requests":r.requests, "errors":r.errors,"items":r.items,
                "items_per_second":r.items as f64/uptime.as_secs_f64().max(0.001),
                "window":r.recent.len(),"wall_ms":quantiles(|s|s.wall),
                "queue_ms":quantiles(|s|s.queue),"inference_ms":quantiles(|s|s.inference),
                "readout_ms":quantiles(|s|s.readout),"audit_ms":quantiles(|s|s.audit),
                "prep_and_other_ms":quantiles(Sample::preparation)});
        }
        stats
    }
}

pub(super) struct Work {
    app: Arc<AppState>,
    cancelled: Arc<AtomicBool>,
    sample: Sample,
}
impl Work {
    pub(super) fn max_seq_len(&self) -> usize {
        self.app.max_seq_len
    }
    pub(super) fn run_built_prompt(&mut self, p: &BuiltPrompt) -> anyhow::Result<DecisionResult> {
        self.submit(&[p])?
            .pop()
            .ok_or_else(|| anyhow::anyhow!("missing inference result"))
    }
    pub(super) fn run_built_prompts_batch(
        &mut self,
        prompts: &[&BuiltPrompt],
    ) -> anyhow::Result<Vec<DecisionResult>> {
        if !self.app.engine.pack {
            prompts.iter().map(|p| self.run_built_prompt(p)).collect()
        } else {
            self.submit(prompts)
        }
    }
    fn submit(&mut self, prompts: &[&BuiltPrompt]) -> anyhow::Result<Vec<DecisionResult>> {
        anyhow::ensure!(!self.cancelled.load(Ordering::Acquire), "request cancelled");
        let (reply, rx) = sync_channel(1);
        let job = Job {
            prompts: prompts.iter().copied().cloned().collect(),
            cancelled: self.cancelled.clone(),
            reply,
        };
        let queued = Instant::now();
        self.app
            .engine
            .tx
            .send(job)
            .map_err(|_| anyhow::anyhow!("GPU worker offline"))?;
        let r = rx
            .recv()
            .map_err(|_| anyhow::anyhow!("GPU job cancelled or worker offline"))?;
        self.sample.queue += r.started.duration_since(queued);
        let results = r.results?;
        anyhow::ensure!(results.len() == prompts.len(), "incorrect result count");
        let readout =
            Duration::from_secs_f64(results.iter().map(|o| o.readout_ms).sum::<f64>() / 1000.0);
        self.sample.readout += readout;
        self.sample.inference += r.elapsed.saturating_sub(readout);
        Ok(results)
    }
    pub(super) fn audit(&mut self, record: impl FnOnce()) {
        let start = Instant::now();
        record();
        self.sample.audit += start.elapsed();
    }
}

impl AppState {
    pub(super) async fn execute<T: Send + 'static>(
        self: &Arc<Self>,
        route: &'static str,
        items: usize,
        start: Instant,
        run: impl FnOnce(&mut Work) -> Result<T, ApiError> + Send + 'static,
    ) -> Result<T, ApiError> {
        let permit = self.semaphore.clone().try_acquire_owned().map_err(|_| {
            self.metrics.record(route, items, false, Sample::default());
            ApiError::ServiceUnavailable("guard server busy; retry shortly".into())
        })?;
        let cancelled = Arc::new(AtomicBool::new(false));
        let _cancel = OnDrop(cancelled.clone(), true);
        let mut work = Work {
            app: self.clone(),
            cancelled,
            sample: Sample::default(),
        };
        tokio::task::spawn_blocking(move || {
            // Keep admission until the blocking worker (including any in-flight job) exits.
            let _permit = permit;
            let result = run(&mut work);
            work.sample.wall = start.elapsed();
            work.app
                .metrics
                .record(route, items, result.is_ok(), work.sample);
            result
        })
        .await
        .map_err(|e| ApiError::Internal(anyhow::anyhow!("request worker failed: {e}")))?
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancelled_jobs_are_skipped_and_health_recovers() {
        let mut calls = 0;
        let queue = Queue::with_runner(Scaling::Checkpoint, false, move |_| {
            calls += 1;
            anyhow::ensure!(calls > 1, "simulated CUDA failure");
            Ok(vec![])
        })
        .unwrap();
        let submit = |cancelled| {
            let (reply, rx) = sync_channel(1);
            queue
                .tx
                .send(Job {
                    prompts: vec![],
                    cancelled: Arc::new(AtomicBool::new(cancelled)),
                    reply,
                })
                .unwrap();
            rx.recv_timeout(Duration::from_secs(2))
        };
        assert!(matches!(
            submit(true),
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected)
        ));
        assert!(submit(false).unwrap().results.is_err());
        assert!(!queue.healthy());
        assert!(submit(false).unwrap().results.is_ok());
        assert!(queue.healthy());
    }

    #[test]
    fn recent_timings_exclude_evicted_samples_and_separate_stages() {
        let m = Metrics::default();
        for i in 0..=2048 {
            m.record(
                "scan",
                1,
                true,
                Sample {
                    wall: Duration::from_millis(i + 10),
                    queue: Duration::from_millis(3),
                    inference: Duration::from_millis(4),
                    readout: Duration::from_millis(1),
                    audit: Duration::from_millis(2),
                },
            );
        }
        let routes = m.routes(Duration::from_secs(1));
        let route = &routes["scan"];
        assert_eq!(route["window"], 2048);
        assert_eq!(route["items"], 2049);
        assert_eq!(route["wall_ms"]["p50"], 1034.0);
        assert_eq!(route["prep_and_other_ms"]["p50"], 1024.0);
    }
    #[test]
    fn request_and_item_counts_are_distinct() {
        let m = Metrics::default();
        m.record(
            "batch",
            6,
            true,
            Sample {
                wall: Duration::from_millis(120),
                ..Default::default()
            },
        );
        m.record("batch", 3, false, Sample::default());
        assert_eq!(m.totals(), (2, 120.0));
        let r = m.routes(Duration::from_secs(1));
        assert_eq!(r["batch"]["items"], 6);
        assert_eq!(r["batch"]["wall_ms"]["p99"], 120.0);
        assert_eq!(r["batch"]["errors"], 1);
    }
}
