//! Read the optional, redacted SafeAgents snapshot. This is a separate journal,
//! never an input to the GPU queue, the scan counters or the persistent audit log.
use crate::safeagents::{parse_snapshot, Snapshot, MAX_BYTES};
use serde_json::{json, Value};
use std::{
    fs,
    io::{self, Read},
    net::IpAddr,
    path::{Path, PathBuf},
};

pub struct SafeAgentsFeed {
    path: PathBuf,
    peer: Option<IpAddr>,
}

impl SafeAgentsFeed {
    pub fn new(path: PathBuf, peer: Option<IpAddr>) -> Self {
        Self {
            path,
            peer: peer.map(|ip| ip.to_canonical()),
        }
    }

    // Use the TCP peer, never a forwarding header supplied by a client.
    pub(super) fn permits(&self, ip: IpAddr) -> bool {
        let ip = ip.to_canonical();
        ip.is_loopback() || self.peer == Some(ip)
    }

    pub(super) async fn dashboard(&self) -> Value {
        let path = self.path.clone();
        match tokio::task::spawn_blocking(move || read_snapshot(&path)).await {
            Ok(Ok(snapshot)) => {
                json!({"status":"ok", "updated_ms":snapshot.updated_ms, "events":snapshot.events})
            }
            // No paths, raw journal data or parser errors in HTTP responses.
            _ => json!({"status":"unavailable"}),
        }
    }
}

fn read_snapshot(path: &Path) -> io::Result<Snapshot> {
    let meta = fs::symlink_metadata(path)?;
    if !meta.is_file() || meta.len() > MAX_BYTES {
        return Err(io::ErrorKind::InvalidData.into());
    }
    let mut bytes = Vec::with_capacity(meta.len() as usize);
    fs::File::open(path)?
        .take(MAX_BYTES + 1)
        .read_to_end(&mut bytes)?;
    parse_snapshot(&bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::Ipv4Addr;

    #[tokio::test]
    async fn only_explicit_proxy_or_local_peer_and_degraded_read() {
        let ip: IpAddr = Ipv4Addr::new(192, 0, 2, 5).into();
        let feed = SafeAgentsFeed::new(PathBuf::new(), Some(ip));
        assert!(feed.permits(ip));
        assert!(feed.permits("::ffff:192.0.2.5".parse().unwrap()));
        assert!(feed.permits("::1".parse().unwrap()));
        assert!(feed.permits("127.0.0.1".parse().unwrap()));
        assert!(!feed.permits("192.0.2.6".parse().unwrap()));
        assert!(!SafeAgentsFeed::new(PathBuf::new(), None).permits(ip));
        assert_eq!(feed.dashboard().await, json!({"status":"unavailable"}));
    }
}
