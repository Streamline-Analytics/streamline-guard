//! On macOS, sleep in the kernel until the file is appended, replaced or removed.
use crate::journal::Journal;
use anyhow::{ensure, Result};
use std::fs::{File, Metadata};
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::fs::MetadataExt;
use std::ptr;
use std::time::Duration;

struct Watch(OwnedFd);

impl Watch {
    fn arm(file: &File) -> io::Result<Self> {
        // SAFETY: kqueue returns a new descriptor on success. OwnedFd closes it exactly once.
        let fd = unsafe { libc::kqueue() };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let queue = Self(unsafe { OwnedFd::from_raw_fd(fd) });
        // SAFETY: the descriptor is live and F_SETFD accepts this integer flag.
        if unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) } < 0 {
            return Err(io::Error::last_os_error());
        }
        queue.add(file)?;
        Ok(queue)
    }

    fn add(&self, file: &File) -> io::Result<()> {
        let fd = self.0.as_raw_fd();
        let change = libc::kevent {
            ident: file.as_raw_fd() as _,
            filter: libc::EVFILT_VNODE,
            flags: libc::EV_ADD | libc::EV_CLEAR,
            fflags: libc::NOTE_WRITE
                | libc::NOTE_EXTEND
                | libc::NOTE_DELETE
                | libc::NOTE_RENAME
                | libc::NOTE_REVOKE
                | libc::NOTE_ATTRIB,
            data: 0,
            udata: ptr::null_mut(),
        };
        // SAFETY: one initialized input event, no output array, both descriptors live.
        if unsafe { libc::kevent(fd, &change, 1, ptr::null_mut(), 0, ptr::null()) } < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    fn wait(&self) -> io::Result<()> {
        let mut event = std::mem::MaybeUninit::<libc::kevent>::uninit();
        loop {
            // SAFETY: the kernel writes up to one event to the supplied storage, never read here.
            let n = unsafe {
                libc::kevent(
                    self.0.as_raw_fd(),
                    ptr::null(),
                    0,
                    event.as_mut_ptr(),
                    1,
                    ptr::null(),
                )
            };
            if n > 0 {
                return Ok(());
            }
            if n < 0 {
                let err = io::Error::last_os_error();
                if err.kind() != io::ErrorKind::Interrupted {
                    return Err(err);
                }
            }
        }
    }
}

fn same_file(a: &Metadata, b: &Metadata) -> bool {
    a.dev() == b.dev() && a.ino() == b.ino()
}

async fn publish_and_wait(journal: &Journal, target: &str) -> Result<()> {
    let mut file = journal.open()?;
    let mut approvals = journal.open_approvals()?;
    // Arm before reading. An append during SSH delivery stays pending in the queue.
    let watch = Watch::arm(&file)?;
    if let (Some(blocks), Some(path)) = (&approvals, &journal.approvals) {
        watch.add(blocks)?;
        ensure!(
            same_file(&blocks.metadata()?, &path.symlink_metadata()?),
            "Approval journal rotated"
        );
    }
    ensure!(
        same_file(&file.metadata()?, &journal.path.symlink_metadata()?),
        "Journal rotated"
    );
    let payload = journal.read(&mut file, approvals.as_mut())?;
    crate::send(target, &payload).await?;
    watch.wait()?;
    Ok(())
}

pub async fn follow(journal: &Journal, target: &str) -> Result<()> {
    let mut delay = 2;
    loop {
        match publish_and_wait(journal, target).await {
            Ok(()) => {
                delay = 2;
                // Combine a burst of small writes. The next read always takes the entire tail.
                tokio::time::sleep(Duration::from_millis(150)).await;
            }
            Err(_) => {
                if delay == 2 {
                    eprintln!("Dashboard update unavailable. Retrying in the background.");
                }
                tokio::time::sleep(Duration::from_secs(delay)).await;
                delay = (delay * 2).min(300);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, io::Write, sync::mpsc};

    #[test]
    fn appends_and_replacements_during_delivery_wake_the_reader() {
        let dir = crate::bridge_tests::Temp::new();
        let journal = dir.journal("{}\n");
        let approvals = journal.path.with_file_name("approvals.jsonl");
        fs::write(&approvals, "").unwrap();
        for (path, replace) in [
            (&journal.path, false),
            (&journal.path, true),
            (&approvals, false),
            (&approvals, true),
        ] {
            let file = journal.open().unwrap();
            let second = File::open(&approvals).unwrap();
            let watch = Watch::arm(&file).unwrap();
            watch.add(&second).unwrap();
            if replace {
                let replacement = path.with_extension("new");
                fs::write(&replacement, "{}\n").unwrap();
                fs::rename(&replacement, path).unwrap();
            } else {
                fs::OpenOptions::new()
                    .append(true)
                    .open(path)
                    .unwrap()
                    .write_all(b"{}\n")
                    .unwrap();
            }
            let (tx, rx) = mpsc::channel();
            std::thread::spawn(move || {
                let _ = tx.send(watch.wait());
            });
            rx.recv_timeout(Duration::from_secs(3)).unwrap().unwrap();
            let watched = if path == &approvals { second } else { file };
            assert_eq!(
                same_file(&watched.metadata().unwrap(), &path.metadata().unwrap()),
                !replace
            );
        }
    }
}
