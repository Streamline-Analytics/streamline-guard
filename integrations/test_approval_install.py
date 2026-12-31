"""Only temporary homes are used when testing the operator installation."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

INSTALLER = Path(__file__).resolve().parent / "omp/install.py"


class InstallTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        self.guard = self.home / ".local/share/streamline-guard"
        self.extension = self.home / ".omp/agent/extensions/streamline-approval.ts"

    def invoke(self, *args, success=True):
        result = subprocess.run([sys.executable, "-I", INSTALLER, *args], env={"HOME": str(self.home)},
                                capture_output=True, text=True)
        self.assertEqual(result.returncode == 0, success, result.stderr)

    def test_verify_without_writing_and_preserve_local_files(self):
        self.invoke("--check", success=False)
        self.assertFalse(self.guard.exists())
        self.invoke()
        self.invoke("--check")
        existing = self.extension.with_name("streamline-web.ts")
        existing.write_text("other extension")
        self.extension.write_text("previous")
        audit = self.guard / "approvals.jsonl"
        audit.write_text("previous events")
        self.invoke("--check", success=False)
        self.invoke()
        self.invoke()
        self.invoke("--check")
        self.assertEqual([p.read_text() for p in self.guard.glob("*.bak")], ["previous"])
        self.assertEqual(existing.read_text(), "other extension")
        self.assertEqual(audit.read_text(), "previous events")
        self.assertEqual(audit.stat().st_mode & 0o777, 0o600)

    def test_do_not_follow_links_or_use_writable_shared_paths(self):
        other = self.home / "other"
        other.mkdir()
        link = self.home / ".omp"
        link.symlink_to(other, target_is_directory=True)
        self.invoke(success=False)
        self.assertFalse(list(other.iterdir()))
        link.unlink()
        link.mkdir()
        link.chmod(0o777)
        self.invoke(success=False)
        self.assertFalse(self.extension.exists())
