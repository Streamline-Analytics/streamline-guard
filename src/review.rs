//! Optional second opinion on selected guard scans. Each FP32 ModernBERT checkpoint is pinned.
//! Scores can add a warning. Only Nemotron decides on automatic blocks.
use anyhow::{ensure, Context, Result};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        Mutex,
    },
    time::{Duration, Instant},
};
use tokenizers::{Tokenizer, TruncationParams};

pub const MODEL: &str = "Horizon-Labs/prompt-injection-guard-small";
pub const REVISION: &str = "e06f9626dc214338093993e1ac7a6bc687b1a555";
pub const WOLF_MODEL: &str = "patronus-studio/wolf-defender-prompt-injection";
pub const WOLF_REVISION: &str = "5b63e45c79e11f54abb9bb2bcff1b0e2b45338f6";
const VOCAB: usize = 256_000;
const FF: usize = 1152;
const WINDOW: usize = 2048;
pub const MAX_WINDOWS: usize = 48;
pub const DEFAULT_THRESHOLD: f32 = 0.90;
pub const WOLF_MIN_DIRECT: f32 = 0.20;
pub const WOLF_DIRECT: f32 = 0.90;
pub const WOLF_WEB: f32 = 0.50;

#[derive(Clone, Copy)]
struct Checkpoint {
    width: usize,
    overlap: usize,
    weights_bytes: u64,
    weights_sha: &'static str,
    tokenizer_bytes: u64,
    tokenizer_sha: &'static str,
}

const HORIZON: Checkpoint = Checkpoint {
    width: 384,
    overlap: 512,
    weights_bytes: 562_583_392,
    weights_sha: "f60c7f0cb7af48f610ae0f20e799f5f3e4c18765b5a02d82f832672c905ecfe0",
    tokenizer_bytes: 34_388_095,
    tokenizer_sha: "d7b0f29200689f4cfd05500ca27aefde6b640efed487b8d9f8f7005beeac61b1",
};
const WOLF: Checkpoint = Checkpoint {
    width: 768,
    overlap: 64,
    weights_bytes: 1_230_141_424,
    weights_sha: "eddf329923a902a80d4778446f300c8a59842c35c42392dd91b778b033c50f8e",
    tokenizer_bytes: 34_363_188,
    tokenizer_sha: "609d8f4c067cd3950f88594c5a802616cea245823836ef5848ee4fc40aab5b6f",
};

// Keep in sync with review::Layout in cuda/review.cu.
impl Checkpoint {
    const fn row(self) -> usize {
        self.width * size_of::<f32>()
    }

    const fn packed(self) -> usize {
        let w = self.width;
        let layer = 4 * w * w + 3 * w * FF + 2 * w;
        (22 * layer + w * w + 4 * w + 2) * size_of::<f32>()
    }

    const fn scratch(self) -> usize {
        let w = self.width;
        (6 * w * WINDOW + 2 * FF * WINDOW + (w / 64) * WINDOW * WINDOW) * size_of::<f32>()
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct WolfScore {
    pub score: f32,
    pub threshold: f32,
    pub windows: usize,
    pub tokens: usize,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ReviewScore {
    pub score: f32,
    pub threshold: f32,
    pub windows: usize,
    pub peak_window: usize,
    pub tokens: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wolf: Option<WolfScore>,
}

#[derive(Default)]
pub struct Timings {
    pub queue: Duration,
    pub inference: Duration,
}

// The two files define the entire model, including the exact vocabulary and tensor order.
// Treat them as immutable for the life of the server, like the primary checkpoint.
fn checked_file(path: &Path, bytes: u64, sha: &str) -> Result<Mmap> {
    let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    ensure!(
        f.metadata()?.len() == bytes,
        "unexpected length for {}",
        path.display()
    );
    // SAFETY: deployment keeps the read-only model files immutable while mapped.
    let map = unsafe { Mmap::map(&f)? };
    ensure!(
        format!("{:x}", Sha256::digest(&map)) == sha,
        "SHA-256 mismatch for {}",
        path.display()
    );
    Ok(map)
}

fn tokenizer(dir: &Path, cfg: Checkpoint) -> Result<Tokenizer> {
    let json = checked_file(
        &dir.join("tokenizer.json"),
        cfg.tokenizer_bytes,
        cfg.tokenizer_sha,
    )?;
    let mut tokenizer = Tokenizer::from_bytes(&json).map_err(anyhow::Error::from_boxed)?;
    tokenizer.with_padding(None);
    tokenizer
        .with_truncation(Some(TruncationParams {
            max_length: WINDOW,
            stride: cfg.overlap,
            ..Default::default()
        }))
        .map_err(anyhow::Error::from_boxed)?;
    Ok(tokenizer)
}

struct Embeddings {
    map: Mmap,
    offset: usize,
    row: usize,
}

impl Embeddings {
    fn load(dir: &Path, cfg: Checkpoint) -> Result<(Self, Vec<u8>)> {
        let width = cfg.width;
        let map = checked_file(
            &dir.join("model.safetensors"),
            cfg.weights_bytes,
            cfg.weights_sha,
        )?;
        let st = SafeTensors::deserialize(&map)?;
        let tensor = |name: &str, shape: &[usize]| -> Result<&[u8]> {
            let t = st.tensor(name)?;
            ensure!(
                t.dtype() == Dtype::F32 && t.shape() == shape,
                "invalid injection review tensor {name}"
            );
            Ok(t.data())
        };
        let table = tensor("model.embeddings.tok_embeddings.weight", &[VOCAB, width])?;
        let offset = table.as_ptr() as usize - map.as_ptr() as usize;
        let mut weights = Vec::with_capacity(cfg.packed());
        // Consecutive row-major matrices in the order consumed by review::forward.
        let mut append = |name: &str, shape: &[usize]| -> Result<()> {
            weights.extend_from_slice(tensor(name, shape)?);
            Ok(())
        };
        append("model.embeddings.norm.weight", &[width])?;
        for layer in 0..22 {
            let k = format!("model.layers.{layer}");
            if layer > 0 {
                append(&format!("{k}.attn_norm.weight"), &[width])?;
            }
            append(&format!("{k}.attn.Wqkv.weight"), &[3 * width, width])?;
            append(&format!("{k}.attn.Wo.weight"), &[width, width])?;
            append(&format!("{k}.mlp_norm.weight"), &[width])?;
            append(&format!("{k}.mlp.Wi.weight"), &[2 * FF, width])?;
            append(&format!("{k}.mlp.Wo.weight"), &[width, FF])?;
        }
        append("model.final_norm.weight", &[width])?;
        append("head.dense.weight", &[width, width])?;
        append("head.norm.weight", &[width])?;
        append("classifier.weight", &[2, width])?;
        append("classifier.bias", &[2])?;
        ensure!(weights.len() == cfg.packed(), "incomplete review model");
        Ok((
            Self {
                map,
                offset,
                row: cfg.row(),
            },
            weights,
        ))
    }

    fn gather(&self, ids: &[u32], out: &mut Vec<u8>) -> Result<()> {
        ensure!(
            (1..=WINDOW).contains(&ids.len()),
            "invalid review window length"
        );
        out.clear();
        out.reserve(ids.len() * self.row);
        for &id in ids {
            ensure!((id as usize) < VOCAB, "invalid review token ID");
            let start = self.offset + id as usize * self.row;
            out.extend_from_slice(&self.map[start..start + self.row]);
        }
        Ok(())
    }
}

#[cfg(feature = "cpu_stub")]
mod device {
    use anyhow::{bail, Result};
    pub struct Runner;
    impl Runner {
        pub fn new(_: &[u8], _: super::Checkpoint) -> Result<Self> {
            bail!("injection review requires a native CUDA build")
        }
        pub fn run(&mut self, _: &[u8]) -> Result<[f32; 2]> {
            bail!("injection review requires a native CUDA build")
        }
    }
}

#[cfg(not(feature = "cpu_stub"))]
mod device {
    use super::{Checkpoint, WINDOW};
    use anyhow::{ensure, Context, Result};
    use std::{
        ffi::c_void,
        ptr::{self, NonNull},
    };

    unsafe extern "C" {
        fn sg_review_create(out: *mut *mut c_void, weights: *const u8, bytes: usize) -> i32;
        fn sg_review_run(ctx: *mut c_void, input: *const u8, bytes: usize, output: *mut f32)
            -> i32;
        fn sg_review_free(ctx: *mut c_void);
    }

    pub struct Runner {
        ctx: NonNull<c_void>,
        row: usize,
    }
    // One owner, serialized by a Mutex. The CUDA primary context on device 0
    // is shared by the workers. The dedicated stream is drained before return.
    unsafe impl Send for Runner {}

    impl Runner {
        pub fn new(weights: &[u8], cfg: Checkpoint) -> Result<Self> {
            ensure!(
                weights.len() == cfg.packed(),
                "incorrect injection review weights"
            );
            let mut p = ptr::null_mut();
            // SAFETY: sg_review_create copies the entire validated buffer synchronously.
            let rc = unsafe { sg_review_create(&mut p, weights.as_ptr(), weights.len()) };
            ensure!(rc == 0, "injection review initialization failed ({rc})");
            Ok(Self {
                ctx: NonNull::new(p).context("null review context")?,
                row: cfg.row(),
            })
        }
        pub fn run(&mut self, input: &[u8]) -> Result<[f32; 2]> {
            ensure!(
                !input.is_empty()
                    && input.len().is_multiple_of(self.row)
                    && input.len() <= WINDOW * self.row,
                "incorrect review input"
            );
            let mut logits = [f32::NAN; 2];
            // SAFETY: input contains whole FP32 rows. The call exclusively owns
            // the context and writes exactly two logits before returning.
            let rc = unsafe {
                sg_review_run(
                    self.ctx.as_ptr(),
                    input.as_ptr(),
                    input.len(),
                    logits.as_mut_ptr(),
                )
            };
            ensure!(rc == 0, "injection review inference failed ({rc})");
            Ok(logits)
        }
    }

    impl Drop for Runner {
        fn drop(&mut self) {
            // SAFETY: no pending work or other owners of the stream or handle.
            unsafe { sg_review_free(self.ctx.as_ptr()) }
        }
    }
}

fn probability([safe, injection]: [f32; 2]) -> Result<f32> {
    ensure!(
        safe.is_finite() && injection.is_finite(),
        "non-finite injection review logits"
    );
    Ok((1.0 / (1.0 + (f64::from(safe) - f64::from(injection)).exp())) as f32)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum, Serialize)]
#[serde(rename_all = "snake_case")]
#[value(rename_all = "snake_case")]
pub enum ReviewMode {
    UserPrompt,
    WebContent,
}

/// Optional second operating point. Both scores must meet their respective
/// cutoffs. This is a warning policy, never a change to Nemotron's score.
#[derive(Clone, Copy, Debug, Serialize, PartialEq)]
pub struct Agreement {
    primary: f32,
    secondary: f32,
}

impl std::str::FromStr for Agreement {
    type Err = &'static str;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        const ERROR: &str = "expected PRIMARY,SECONDARY with both probabilities in (0, 1]";
        let parse = |s: &str| {
            s.trim()
                .parse::<f32>()
                .ok()
                .filter(|&p| p > 0. && p <= 1.)
                .ok_or(ERROR)
        };
        let (a, b) = value.split_once(',').ok_or(ERROR)?;
        Ok(Self {
            primary: parse(a)?,
            secondary: parse(b)?,
        })
    }
}

fn warning_threshold(base: f32, agreement: Option<Agreement>, primary: f32) -> f32 {
    match agreement {
        Some(rule) if primary >= rule.primary => rule.secondary,
        _ => base,
    }
}

// Wolf aggregates the two logits separately over all windows before computing
// the probability. Pooling probabilities or taking a maximum changes decisions.
fn wolf_probability(rows: &[[f32; 2]]) -> Result<f32> {
    ensure!(!rows.is_empty(), "missing Wolf logits");
    if rows.len() == 1 {
        return probability(rows[0]);
    }
    ensure!(
        rows.iter().flatten().all(|x| x.is_finite()),
        "invalid Wolf logits"
    );
    let smooth = |col: usize| {
        let max = rows
            .iter()
            .map(|r| f64::from(r[col]))
            .fold(f64::NEG_INFINITY, f64::max);
        let sum = rows
            .iter()
            .map(|r| ((f64::from(r[col]) - max) / 0.1).exp())
            .sum::<f64>();
        max + 0.1 * (sum / rows.len() as f64).ln()
    };
    Ok((1. / (1. + (smooth(0) - smooth(1)).exp())) as f32)
}

struct Classifier {
    tokenizer: Tokenizer,
    embeddings: Embeddings,
    gpu: Mutex<device::Runner>,
    healthy: AtomicBool,
}

struct Output {
    logits: Vec<[f32; 2]>,
    tokens: usize,
}

impl Classifier {
    fn load(dir: &Path, cfg: Checkpoint) -> Result<Self> {
        let tokenizer = tokenizer(dir, cfg)?;
        let (embeddings, weights) = Embeddings::load(dir, cfg)?;
        let gpu = device::Runner::new(&weights, cfg)?;
        drop(weights);
        let classifier = Self {
            tokenizer,
            embeddings,
            gpu: Mutex::new(gpu),
            healthy: AtomicBool::new(true),
        };
        // Initialize the CUDA libraries and validate an entire pass before readiness.
        let test = classifier
            .run(
                "A short message.",
                &AtomicBool::new(false),
                &mut Timings::default(),
            )?
            .context("unexpected review warmup length")?;
        probability(test.logits[0])?;
        Ok(classifier)
    }

    fn healthy(&self) -> bool {
        !self.gpu.is_poisoned() && self.healthy.load(Ordering::Acquire)
    }

    fn run(
        &self,
        text: &str,
        cancelled: &AtomicBool,
        timings: &mut Timings,
    ) -> Result<Option<Output>> {
        ensure!(!cancelled.load(Ordering::Acquire), "request cancelled");
        let encoded = self
            .tokenizer
            .encode(text, true)
            .map_err(anyhow::Error::from_boxed)?;
        let windows = 1 + encoded.get_overflowing().len();
        if windows > MAX_WINDOWS {
            return Ok(None);
        }
        let mut input = Vec::new();
        let mut output = Output {
            logits: Vec::with_capacity(windows),
            tokens: 0,
        };
        for w in std::iter::once(&encoded).chain(encoded.get_overflowing()) {
            self.embeddings.gather(w.get_ids(), &mut input)?;
            let queued = Instant::now();
            let mut gpu = self
                .gpu
                .lock()
                .map_err(|_| anyhow::anyhow!("review worker unavailable"))?;
            timings.queue += queued.elapsed();
            ensure!(!cancelled.load(Ordering::Acquire), "request cancelled");
            let started = Instant::now();
            let logits = gpu.run(&input).and_then(|row| {
                ensure!(
                    row.iter().all(|v| v.is_finite()),
                    "non-finite review output"
                );
                Ok(row)
            });
            timings.inference += started.elapsed();
            self.healthy.store(logits.is_ok(), Ordering::Release);
            drop(gpu);
            output.logits.push(logits?);
            output.tokens += w.len();
        }
        Ok(Some(output))
    }
}

impl ReviewScore {
    fn wolf_threshold(&self, mode: ReviewMode) -> Option<f32> {
        if self.score >= self.threshold {
            return None;
        }
        match mode {
            ReviewMode::UserPrompt if self.score >= WOLF_MIN_DIRECT => Some(WOLF_DIRECT),
            ReviewMode::WebContent => Some(WOLF_WEB),
            ReviewMode::UserPrompt => None,
        }
    }

    pub fn warning(&self) -> Option<f32> {
        if self.score >= self.threshold {
            return Some(self.score);
        }
        // Wolf's published cutoff is strict, unlike the inclusive Horizon threshold.
        self.wolf.filter(|w| w.score > w.threshold).map(|w| w.score)
    }
}

pub struct InjectionReview {
    pub modes: Vec<ReviewMode>,
    pub wolf_modes: Vec<ReviewMode>,
    pub agreement: Option<Agreement>,
    pub threshold: f32,
    horizon: Classifier,
    wolf: Option<Classifier>,
}

impl InjectionReview {
    pub fn load(
        dir: &Path,
        threshold: f32,
        modes: Vec<ReviewMode>,
        agreement: Option<Agreement>,
        wolf_dir: Option<&Path>,
        wolf_modes: Option<Vec<ReviewMode>>,
    ) -> Result<Self> {
        ensure!(!modes.is_empty(), "no review modes configured");
        ensure!(
            threshold > 0.0 && threshold <= 1.0,
            "injection review requires 0 < threshold <= 1"
        );
        ensure!(
            agreement.is_none_or(|a| a.secondary <= threshold),
            "agreement cannot increase the review threshold"
        );
        let wolf_modes = match (wolf_dir, wolf_modes) {
            (None, None) => vec![],
            (Some(_), None) => modes.clone(),
            (directory, Some(selected)) => {
                ensure!(directory.is_some(), "Wolf modes require a Wolf model");
                ensure!(
                    !selected.is_empty() && selected.iter().all(|mode| modes.contains(mode)),
                    "Wolf modes must be a nonempty subset of the enabled review modes"
                );
                selected
            }
        };
        let horizon = Classifier::load(dir, HORIZON)?;
        let wolf = wolf_dir
            .map(|path| Classifier::load(path, WOLF))
            .transpose()?;
        Ok(Self {
            modes,
            wolf_modes,
            agreement,
            threshold,
            horizon,
            wolf,
        })
    }

    pub fn has_wolf(&self) -> bool {
        self.wolf.is_some()
    }

    pub fn gpu_weights(&self) -> usize {
        HORIZON.packed().next_multiple_of(256)
            + usize::from(self.has_wolf()) * WOLF.packed().next_multiple_of(256)
    }

    pub fn gpu_scratch(&self) -> usize {
        HORIZON.scratch() + usize::from(self.has_wolf()) * WOLF.scratch()
    }

    pub fn healthy(&self) -> bool {
        self.horizon.healthy() && self.wolf.as_ref().is_none_or(Classifier::healthy)
    }

    /// None means the caller must reject an over-limit input. Never return
    /// a partial score for a document that exceeded the window budget.
    pub fn scan(
        &self,
        text: &str,
        mode: ReviewMode,
        primary: f32,
        cancelled: &AtomicBool,
        timings: &mut Timings,
    ) -> Result<Option<ReviewScore>> {
        let Some(horizon) = self.horizon.run(text, cancelled, timings)? else {
            return Ok(None);
        };
        let mut result = ReviewScore {
            score: 0.0,
            threshold: warning_threshold(self.threshold, self.agreement, primary),
            windows: horizon.logits.len(),
            peak_window: 0,
            tokens: horizon.tokens,
            wolf: None,
        };
        for (idx, row) in horizon.logits.into_iter().enumerate() {
            let p = probability(row)?;
            if p > result.score {
                result.score = p;
                result.peak_window = idx;
            }
        }
        let wolf = self
            .wolf
            .as_ref()
            .filter(|_| self.wolf_modes.contains(&mode));
        if let (Some(wolf), Some(threshold)) = (wolf, result.wolf_threshold(mode)) {
            let Some(output) = wolf.run(text, cancelled, timings)? else {
                return Ok(None);
            };
            result.wolf = Some(WolfScore {
                score: wolf_probability(&output.logits)?,
                threshold,
                windows: output.logits.len(),
                tokens: output.tokens,
            });
        }
        Ok(Some(result))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn probabilities_require_finite_logits() {
        assert_eq!(probability([1., 1.]).unwrap(), 0.5);
        assert_eq!(probability([-1e20, 1e20]).unwrap(), 1.0);
        assert_eq!(probability([1e20, -1e20]).unwrap(), 0.0);
        assert!(probability([f32::NAN, 0.]).is_err());
        assert!(probability([0., f32::INFINITY]).is_err());
    }

    #[test]
    fn wolf_pools_classes_and_obeys_strict_thresholds() {
        assert_eq!(
            wolf_probability(&[[1., 2.]]).unwrap(),
            probability([1., 2.]).unwrap()
        );
        assert_eq!(
            wolf_probability(&[[900., -900.], [-900., 900.]]).unwrap(),
            0.50
        );
        assert!(wolf_probability(&[[1., 0.], [0., f32::NAN]]).is_err());
        assert!(wolf_probability(&[]).is_err());
        let mut review = ReviewScore {
            score: 0.19,
            threshold: 0.50,
            windows: 1,
            peak_window: 0,
            tokens: 20,
            wolf: None,
        };
        assert_eq!(review.wolf_threshold(ReviewMode::UserPrompt), None);
        assert_eq!(review.wolf_threshold(ReviewMode::WebContent), Some(0.50));
        review.score = 0.20;
        assert_eq!(review.wolf_threshold(ReviewMode::UserPrompt), Some(0.90));
        review.wolf = Some(WolfScore {
            score: 0.90,
            threshold: 0.90,
            windows: 1,
            tokens: 20,
        });
        assert_eq!(review.warning(), None);
        review.wolf.as_mut().unwrap().score = 0.91;
        assert_eq!(review.warning(), Some(0.91));
        review.score = 0.50;
        assert_eq!(review.wolf_threshold(ReviewMode::WebContent), None);
        assert_eq!(review.wolf_threshold(ReviewMode::UserPrompt), None);
    }

    #[test]
    fn device_layout_matches_native_allocations() {
        assert_eq!(HORIZON.packed(), 169_353_224);
        assert_eq!(HORIZON.scratch(), 138_412_032);
        assert_eq!(WOLF.packed(), 443_695_112);
        assert_eq!(WOLF.scratch(), 257_949_696);
    }

    #[test]
    fn reject_invalid_threshold_before_opening_model() {
        for t in [0., -0.1, 1.1, f32::NAN, f32::INFINITY] {
            let result = InjectionReview::load(
                Path::new("."),
                t,
                vec![ReviewMode::UserPrompt],
                None,
                None,
                None,
            );
            assert!(result.err().unwrap().to_string().contains("threshold"));
        }
    }

    #[test]
    fn agreement_lowers_the_warning_threshold_only_with_primary_support() {
        let rule = Some("0.05,0.50".parse::<Agreement>().unwrap());
        assert_eq!(warning_threshold(0.90, None, 0.20), 0.90);
        assert_eq!(warning_threshold(0.90, rule, 0.05_f32.next_down()), 0.90);
        assert_eq!(warning_threshold(0.90, rule, 0.05), 0.50);
        assert_eq!(warning_threshold(0.90, rule, 0.32), 0.50);
        let err = InjectionReview::load(
            Path::new("."),
            0.4,
            vec![ReviewMode::UserPrompt],
            rule,
            None,
            None,
        );
        assert!(err.err().unwrap().to_string().contains("cannot increase"));
        for value in [
            "", "0.5", "0,1", "1,2", "1.1,0.5", "NaN,0.5", "0.1,-1", "0.1,NaN", "1,1,1",
        ] {
            assert!(value.parse::<Agreement>().is_err(), "{value}");
        }
    }

    #[test]
    fn wolf_cannot_enable_an_unreviewed_mode() {
        use ReviewMode::{UserPrompt, WebContent};
        for (dir, selected) in [
            (None, vec![UserPrompt]),
            (Some(Path::new(".")), vec![]),
            (Some(Path::new(".")), vec![UserPrompt, WebContent]),
        ] {
            let result = InjectionReview::load(
                Path::new("."),
                DEFAULT_THRESHOLD,
                vec![UserPrompt],
                None,
                dir,
                Some(selected),
            );
            assert!(result.err().unwrap().to_string().contains("Wolf modes"));
        }
    }

    #[test]
    fn check_digest_and_file_size() {
        let p = Path::new("Cargo.toml");
        let size = p.metadata().unwrap().len();
        assert!(checked_file(p, size, HORIZON.weights_sha).is_err());
        assert!(checked_file(p, 1, HORIZON.weights_sha).is_err());
    }

    #[test]
    #[ignore = "requires pinned review checkpoint"]
    fn review_checkpoint_layout_and_tokenization() {
        for (cfg, key) in [
            (HORIZON, "STREAMLINE_GUARD_TEST_REVIEW_DIR"),
            (WOLF, "STREAMLINE_GUARD_TEST_WOLF_DIR"),
        ] {
            if let Some(dir) = std::env::var_os(key) {
                check_layout(Path::new(&dir), cfg);
            } else {
                eprintln!("no {key} set, skipping fixture");
            }
        }
    }

    fn check_layout(dir: &Path, cfg: Checkpoint) {
        let tok = tokenizer(dir, cfg).unwrap();
        let (table, pack) = Embeddings::load(dir, cfg).unwrap();
        assert_eq!(pack.len(), cfg.packed());
        let doc = tok.encode(" document".repeat(2100), true).unwrap();
        assert_eq!(doc.len(), WINDOW);
        let overflow = doc.get_overflowing();
        assert!(!overflow.is_empty());
        assert_eq!(
            &doc.get_ids()[WINDOW - 1 - cfg.overlap..WINDOW - 1],
            &overflow[0].get_ids()[1..=cfg.overlap]
        );
        let mut buf = vec![];
        table.gather(doc.get_ids(), &mut buf).unwrap();
        assert_eq!(buf.len(), WINDOW * cfg.row());
        assert!(table.gather(&[], &mut buf).is_err());
        assert!(table.gather(&[VOCAB as u32], &mut buf).is_err());
        assert!(table.gather(&vec![0; WINDOW + 1], &mut buf).is_err());
    }

    /// Optional public prompts and window references from bench/review_reference.py.
    /// Even a CPU build can verify the exact token sequence of every window.
    #[test]
    #[ignore = "requires reference vectors and pinned review model"]
    fn review_scores_match_reference() -> Result<()> {
        check_vectors(HORIZON, "REVIEW")
    }

    #[test]
    #[ignore = "requires reference vectors and pinned Wolf model"]
    fn wolf_scores_match_reference() -> Result<()> {
        check_vectors(WOLF, "WOLF")
    }

    fn check_vectors(cfg: Checkpoint, name: &str) -> Result<()> {
        use std::io::{BufRead, BufReader};

        #[derive(Deserialize)]
        struct Example {
            #[cfg(not(feature = "cpu_stub"))]
            id: String,
            #[cfg(not(feature = "cpu_stub"))]
            label: String,
            content: String,
            windows: Vec<Window>,
            pooled: Option<f32>,
        }
        #[derive(Deserialize)]
        struct Window {
            p: f32,
            tokens: usize,
            sha256: String,
            logits: Option<[f32; 2]>,
        }
        let Some(path) = std::env::var_os(format!("STREAMLINE_GUARD_TEST_{name}_INPUTS")) else {
            eprintln!("no STREAMLINE_GUARD_TEST_{name}_INPUTS set, skipping reference vectors");
            return Ok(());
        };
        let dir = std::path::PathBuf::from(
            std::env::var_os(format!("STREAMLINE_GUARD_TEST_{name}_DIR"))
                .with_context(|| format!("set STREAMLINE_GUARD_TEST_{name}_DIR"))?,
        );
        let tok = tokenizer(&dir, cfg)?;
        // The live cascade deliberately skips some models. A fixture run can
        // export unconditional scores for offline policy comparisons. Do not
        // copy text or token IDs into the output, or overwrite an earlier run.
        #[cfg(not(feature = "cpu_stub"))]
        let mut predictions = Vec::new();
        #[cfg(not(feature = "cpu_stub"))]
        let destination = std::env::var_os(format!("STREAMLINE_GUARD_TEST_{name}_SCORES"));
        #[cfg(not(feature = "cpu_stub"))]
        let (table, mut gpu, mut max_delta) = {
            let (table, weights) = Embeddings::load(&dir, cfg)?;
            (table, device::Runner::new(&weights, cfg)?, 0_f32)
        };
        let mut examples = 0;
        let mut windows = 0;
        for line in BufReader::new(File::open(path)?).lines() {
            let row: Example = serde_json::from_str(&line?)?;
            let mut logits = Vec::new();
            ensure!(
                row.pooled.is_some() == (name == "WOLF"),
                "wrong reference model"
            );
            let e = tok
                .encode(row.content, true)
                .map_err(anyhow::Error::from_boxed)?;
            ensure!(
                row.windows.len() == 1 + e.get_overflowing().len(),
                "window count at {examples}"
            );
            for (actual, expected) in std::iter::once(&e)
                .chain(e.get_overflowing())
                .zip(row.windows)
            {
                ensure!(
                    (0.0..=1.).contains(&expected.p) && actual.len() == expected.tokens,
                    "invalid reference at {windows}"
                );
                let mut h = Sha256::new();
                for id in actual.get_ids() {
                    h.update(id.to_le_bytes());
                }
                ensure!(
                    format!("{:x}", h.finalize()) == expected.sha256,
                    "review token mismatch at {windows}"
                );
                ensure!(
                    expected.logits.is_some() == row.pooled.is_some(),
                    "wrong reference format"
                );
                #[cfg(feature = "cpu_stub")]
                if let Some(pair) = expected.logits {
                    logits.push(pair);
                }
                #[cfg(not(feature = "cpu_stub"))]
                {
                    let mut buf = vec![];
                    table.gather(actual.get_ids(), &mut buf)?;
                    let values = gpu.run(&buf)?;
                    logits.push(values);
                    let p = probability(values)?;
                    let delta = (p - expected.p).abs();
                    ensure!(
                        delta <= 1e-4,
                        "review score mismatch at {windows} ({delta})"
                    );
                    max_delta = max_delta.max(delta);
                    for t in [0.2, 0.5, 0.8, 0.90, 0.95, 0.99] {
                        ensure!(
                            (p >= t) == (expected.p >= t),
                            "changed decision at {windows}, threshold {t}"
                        );
                    }
                }
                windows += 1;
            }
            if let Some(expected) = row.pooled {
                let p = wolf_probability(&logits)?;
                ensure!(
                    (p - expected).abs() <= 1e-4,
                    "pooled score mismatch at {examples}"
                );
                for t in [0.5, 0.90] {
                    ensure!(
                        (p > t) == (expected > t),
                        "Wolf decision mismatch at {examples}"
                    );
                }
                #[cfg(not(feature = "cpu_stub"))]
                {
                    max_delta = max_delta.max((p - expected).abs());
                }
            }
            #[cfg(not(feature = "cpu_stub"))]
            if destination.is_some() {
                ensure!(
                    row.id.len() == 64
                        && row.id.bytes().all(|b| b.is_ascii_hexdigit())
                        && matches!(row.label.as_str(), "allow" | "block"),
                    "invalid public example identifier or label"
                );
                let mut record = serde_json::json!({"id": row.id, "label": row.label});
                if row.pooled.is_some() {
                    record["pooled"] = wolf_probability(&logits)?.into();
                } else {
                    let scores = logits
                        .into_iter()
                        .map(probability)
                        .collect::<Result<Vec<_>>>()?;
                    record["windows"] = scores
                        .into_iter()
                        .map(|p| serde_json::json!({"p": p}))
                        .collect();
                }
                serde_json::to_writer(&mut predictions, &record)?;
                predictions.push(b'\n');
            }
            examples += 1;
        }
        ensure!(examples > 0, "empty reference file");
        #[cfg(not(feature = "cpu_stub"))]
        if let Some(path) = destination {
            use std::{io::Write, os::unix::fs::OpenOptionsExt};
            File::options()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(path)?
                .write_all(&predictions)?;
        }
        println!("injection review examples={examples} windows={windows}");
        #[cfg(not(feature = "cpu_stub"))]
        println!("max_abs_delta={max_delta}");
        Ok(())
    }
}
