"""Run a generated Python program and its assertions under macOS Seatbelt."""

from dataclasses import dataclass
import ctypes
import errno
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import sysconfig
import tempfile
import time
from typing import Literal


_SANDBOX = Path("/usr/bin/sandbox-exec")
_MEMORY_BYTES = 256 * 1024 * 1024
_POLL_S = 0.01
_CONTROL_BYTES = 4096


@dataclass(frozen=True)
class SandboxResult:
    status: Literal["passed", "test_failure", "timeout", "resource_limit", "infrastructure_error"]
    detail: str = ""


# The launcher applies Seatbelt before Python starts. Bootstrap checks run
# before the source is read, with its directory and environment already set.
_BOOTSTRAP = r"""
import errno
import os
from pathlib import Path
import resource
import socket
import sys

report_fd, cpu_s, write_probe, read_probe = sys.argv[1:]
report = os.write
exit_now = os._exit

def finish(status, detail=""):
    report(int(report_fd), (status + "\n" + detail).encode("utf-8", "replace")[:300])
    exit_now(0)

def must_deny(action):
    try:
        action()
    except OSError as error:
        if error.errno in (errno.EACCES, errno.EPERM):
            return
        raise
    raise RuntimeError("Seatbelt allowed a forbidden operation")

def fork_probe():
    pid = os.fork()
    if not pid:
        exit_now(0)
    os.waitpid(pid, 0)

def bind_probe():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))

try:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (int(cpu_s), int(cpu_s)))
    files = min(resource.getrlimit(resource.RLIMIT_NOFILE)[0], 32)
    resource.setrlimit(resource.RLIMIT_NOFILE, (files, files))
    must_deny(lambda: Path(read_probe).read_bytes())
    must_deny(lambda: Path(write_probe).write_bytes(b"probe"))
    must_deny(fork_probe)
    must_deny(bind_probe)
    source = sys.stdin.buffer.read().decode("utf-8")
except BaseException as error:
    finish("infrastructure_error", str(error))

report(int(report_fd), b"ready\n")
try:
    exec(compile(source, "<candidate>", "exec"), {"__name__": "__main__"})
except MemoryError:
    finish("resource_limit", "MemoryError")
except BaseException as error:
    finish("test_failure", type(error).__name__)
finish("passed")
"""


class _ProcUsage(ctypes.Structure):
    # Darwin <sys/resource.h>, struct rusage_info_v0.
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64)
        for name in ("user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups",
                     "pageins", "wired_size", "resident_size", "phys_footprint",
                     "proc_start_abstime", "proc_exit_abstime")
    ]


def _memory_reader():
    rusage = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True).proc_pid_rusage
    rusage.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.POINTER(_ProcUsage))
    rusage.restype = ctypes.c_int
    usage = _ProcUsage()

    def read(pid):
        if rusage(pid, 0, ctypes.byref(usage)) != 0:  # RUSAGE_INFO_V0
            code = ctypes.get_errno()
            if code == errno.ESRCH:
                return 0
            raise OSError(code, os.strerror(code))
        return usage.resident_size

    if not read(os.getpid()):
        raise OSError("Cannot monitor resident memory")
    return read


def _profile(executable, source):
    def rule(kind, path):
        return f"({kind} {json.dumps(str(path), ensure_ascii=False)})"

    stdlib = Path(sysconfig.get_path("stdlib")).resolve()
    library = sysconfig.get_config_var("LIBDIR")
    shared_python = sysconfig.get_config_var("LDLIBRARY")
    shared_paths = ()
    if library and shared_python and shared_python.endswith(".dylib"):
        shared_paths = (rule("literal", (Path(library) / shared_python).resolve()),)
    runtime = " ".join((
        rule("literal", executable),
        rule("subpath", stdlib),
        rule("subpath", "/usr/lib"),
        rule("subpath", "/System/Library"),
        *shared_paths,
    ))
    return "\n".join((
        "(version 1)",
        "(deny default)",
        f"(allow process-exec* {rule('literal', executable)})",
        f"(allow file-read* file-map-executable {runtime})",
        f"(deny file-read* file-map-executable {rule('subpath', stdlib / 'site-packages')})",
        f"(deny file-read* file-map-executable {rule('subpath', stdlib / 'dist-packages')})",
        f"(allow file-read* {rule('literal', source)})",
        '(allow file-read-data (literal "/"))',
        "(deny process-fork)",
        "(deny network*)",
    ))


def _reap(process, flags):
    pid, status, usage = os.wait4(process.pid, flags)
    if pid:
        process.returncode = os.waitstatus_to_exitcode(status)
        return usage.ru_maxrss
    return None


def _supervise(process, read_memory, timeout_s, memory_bytes):
    end = time.monotonic() + timeout_s
    stop_reason = None
    try:
        while (peak := _reap(process, os.WNOHANG)) is None:
            if read_memory(process.pid) > memory_bytes:
                stop_reason = "resource_limit"
                break
            remaining = end - time.monotonic()
            if remaining <= 0:
                stop_reason = "timeout"
                break
            time.sleep(min(_POLL_S, remaining))
    finally:
        if process.returncode is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            peak = _reap(process, 0)
    if peak > memory_bytes:
        return "resource_limit"
    return stop_reason


def _result(control_fd, returncode, stopped):
    os.set_blocking(control_fd, False)
    try:
        raw = os.read(control_fd, _CONTROL_BYTES).decode("utf-8", "replace")
    except BlockingIOError:
        raw = ""
    ready = raw.startswith("ready\n")
    if stopped == "resource_limit":
        return SandboxResult(stopped, "Resident memory budget exceeded")
    if stopped == "timeout" or returncode == -signal.SIGXCPU:
        if not ready:
            return SandboxResult("infrastructure_error", "Sandbox startup timed out")
        return SandboxResult("timeout", "Execution timed out")
    if not ready:
        _, _, detail = raw.partition("\n")
        return SandboxResult("infrastructure_error", detail or f"Sandbox startup exited with {returncode}")
    status, _, detail = raw.removeprefix("ready\n").partition("\n")
    if returncode == 0 and status in ("passed", "test_failure", "resource_limit"):
        return SandboxResult(status, detail)
    return SandboxResult("test_failure", f"Candidate exited before reporting assertions ({returncode})")


def run_python(source: str, *, timeout_s: float = 3.0,
               memory_bytes: int = _MEMORY_BYTES) -> SandboxResult:
    """Run once with an empty environment, a read-only profile and no network.

    The host samples RSS during execution and checks the kernel's peak RSS
    after exit. Allocation can briefly exceed the budget between samples.
    """
    if not math.isfinite(timeout_s) or timeout_s <= 0 or memory_bytes <= 0:
        raise ValueError("Execution budgets must be positive and finite")
    if sys.platform != "darwin" or not os.access(_SANDBOX, os.X_OK):
        return SandboxResult("infrastructure_error", "macOS Seatbelt is unavailable")

    try:
        read_memory = _memory_reader()
        executable = Path(sys.executable).resolve(strict=True)
        with tempfile.TemporaryDirectory(prefix="basil-quality-") as scratch:
            root = Path(scratch).resolve()
            source_path = root / "source.py"
            source_path.write_text(source, encoding="utf-8")
            read_probe = root / "read-probe"
            read_probe.write_bytes(b"canary")
            control, report = os.pipe()
            try:
                with source_path.open("rb") as stdin:
                    command = [
                        str(_SANDBOX), "-p", _profile(executable, source_path),
                        str(executable), "-I", "-S", "-B", "-c", _BOOTSTRAP,
                        str(report), str(math.ceil(timeout_s) + 1), str(root / "write-probe"),
                        str(read_probe),
                    ]
                    process = subprocess.Popen(
                        command, cwd=root, env={}, stdin=stdin,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                        start_new_session=True, pass_fds=(report,),
                    )
                stopped = _supervise(process, read_memory, timeout_s, memory_bytes)
                return _result(control, process.returncode, stopped)
            finally:
                os.close(report)
                os.close(control)
    except (AttributeError, OSError) as error:
        return SandboxResult("infrastructure_error", str(error))
