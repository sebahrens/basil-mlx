"""Focused isolation tests for generated benchmark code on macOS."""

import os
from pathlib import Path
import socket
import sys
import tempfile
import unittest
from unittest.mock import patch

import quality_sandbox as sandbox


@unittest.skipUnless(sys.platform == "darwin", "requires macOS Seatbelt")
class SandboxExecutionTests(unittest.TestCase):
    def assert_status(self, source, status, **options):
        result = sandbox.run_python(source, **options)
        self.assertEqual(result.status, status, result.detail)
        return result

    def test_results(self):
        self.assert_status("import math; assert math.isqrt(9) == 3", "passed")
        self.assertEqual(self.assert_status("assert False", "test_failure").detail, "AssertionError")
        self.assertEqual(self.assert_status("def (", "test_failure").detail, "SyntaxError")
        self.assert_status("import os; os._exit(0)", "test_failure")

    def test_no_inherited_secrets_or_filesystem_access(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"BASIL_SECRET": "secret"}):
            canary = Path(tmp, "secret.txt")
            canary.write_text("secret")
            source = f"""
import os
from pathlib import Path
assert "BASIL_SECRET" not in os.environ
assert "HOME" not in os.environ
outside = Path({str(canary)!r})
for attempt in (outside.read_text, lambda: outside.write_text("changed"),
                lambda: Path("new.txt").write_text("changed")):
    try:
        attempt()
    except PermissionError:
        pass
    else:
        raise AssertionError("Filesystem operation was allowed")
"""
            self.assert_status(source, "passed")
            self.assertEqual(canary.read_text(), "secret")

    def test_network_and_process_creation_denied(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            source = f"""
import os
import socket
try:
    with socket.socket() as sock:
        sock.connect({listener.getsockname()!r})
except PermissionError:
    pass
else:
    raise AssertionError("Loopback connection was allowed")

try:
    pid = os.fork()
except PermissionError:
    pass
else:
    if pid == 0:
        os._exit(1)
    os.waitpid(pid, 0)
    raise AssertionError("Fork was allowed")
"""
            self.assert_status(source, "passed")

    def test_timeout_process_is_reaped(self):
        pids = []
        supervise = sandbox._supervise

        def record_process(process, *args):
            pids.append(process.pid)
            return supervise(process, *args)

        with patch.object(sandbox, "_supervise", side_effect=record_process):
            self.assert_status("while True: pass", "timeout", timeout_s=0.5)
        self.assertEqual(len(pids), 1)
        with self.assertRaises(ProcessLookupError):
            os.kill(pids[0], 0)

    def test_resident_memory_budget(self):
        source = "x = bytearray(80 * 2**20); x[::4096] = b'x' * len(x[::4096])"
        self.assert_status(source, "resource_limit", memory_bytes=50 * 2**20)

    def test_unavailable_or_unconfined_launcher_fails_closed(self):
        with patch.object(sandbox, "_SANDBOX", Path("/missing/basil-sandbox-exec")):
            self.assert_status("pass", "infrastructure_error")
        with tempfile.TemporaryDirectory() as tmp:
            canary = Path(tmp, "candidate-must-not-run")
            with patch.object(sandbox, "_profile", return_value="(version 1)(allow default)"):
                self.assert_status(
                    f"open({str(canary)!r}, 'w').close()", "infrastructure_error"
                )
            self.assertFalse(canary.exists())

    def test_unavailable_memory_monitor_fails_closed(self):
        with (patch.object(sandbox, "_memory_reader", side_effect=OSError("unavailable")),
              patch.object(sandbox.subprocess, "Popen") as launch):
            self.assert_status("pass", "infrastructure_error")
            launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
