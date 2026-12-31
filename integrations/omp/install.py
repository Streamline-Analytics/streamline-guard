"""Install or verify the two Guard clients without editing running services."""

import argparse
import os
from pathlib import Path
import stat
import tempfile

HERE = Path(__file__).resolve().parent
HOME = Path.home()
GUARD = HOME / ".local/share/streamline-guard"
TARGETS = {
    HOME / ".omp/agent/extensions/streamline-approval.ts": HERE / "streamline-approval.ts",
    GUARD / "clients/guard_proxy.py": HERE.parent / "safeagents/guard_proxy.py",
}


def check_path(path, directory=False):
    info = path.lstat()
    valid = stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode) and info.st_nlink == 1
    if not valid or info.st_uid != os.geteuid() or info.st_mode & (0o022 if directory else 0o077):
        raise SystemExit(f"Expected an owned, private path at {path}")


def install(check=False):
    os.umask(0o077)
    audit = GUARD / "approvals.jsonl"
    for path in [*TARGETS, audit]:
        parent = HOME
        for part in path.parent.relative_to(HOME).parts:
            parent = parent / part
            if not check:
                parent.mkdir(mode=0o700, exist_ok=True)
            check_path(parent, directory=True)
        if check or path.exists() or path.is_symlink():
            check_path(path)

    if not check:
        if not audit.exists():
            audit.touch(mode=0o600, exist_ok=False)
        for path, source in TARGETS.items():
            content = source.read_bytes()
            if path.exists():
                if path.read_bytes() == content:
                    continue
                # Keep backups outside the auto-loaded extensions directory.
                with tempfile.NamedTemporaryFile(dir=GUARD, prefix=path.name + ".", suffix=".bak", delete=False) as backup:
                    backup.write(path.read_bytes())
                    print(f"Saved previous copy to {backup.name}")
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
                temp.write(content)
            os.replace(temp.name, path)

    check_path(audit)
    for path, source in TARGETS.items():
        check_path(path)
        if path.read_bytes() != source.read_bytes():
            raise SystemExit(f"Installed file differs from checkout at {path}")
    print("Guard client files verified. Running processes and service settings are unchanged.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check installed files without writing")
    install(parser.parse_args().check)
