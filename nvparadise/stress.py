from __future__ import annotations

import datetime as dt
import json
import math
import os
import pwd
import re
import signal
import stat
import subprocess
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

from . import cmp_driver, thermals
from .files import atomic_write, write_json
from .host import HostError, normalize_bdf, run

FAILURE_MARKERS = (
    "NVRM: Xid",
    "RmInitAdapter failed",
    "GPU recovery action",
    "GPU reset required",
    "GPU reset failed",
    "nvidia-modeset: ERROR",
    "nvidia-uvm: fatal",
    "fatal UVM",
    "fallen off the bus",
    "GPU has fallen off",
    "general protection fault",
    "kernel BUG",
    "CTX SWITCH TIMEOUT",
)

ANSI_ESCAPE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*(?:\x07|\x1b\\))")
HASHRATE = re.compile(
    r"(?<![\w.])(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>[kKmMgGtT]?)\s*[hH]/s\b"
)
HASHRATE_MULTIPLIERS = {
    "": 1.0,
    "k": 1_000.0,
    "m": 1_000_000.0,
    "g": 1_000_000_000.0,
    "t": 1_000_000_000_000.0,
}
JETSKI_FAILURE_MARKERS = (
    "startup stalled",
    "restarting its cuda process",
    "gpu shutdown exceeded",
)
JETSKI_WALLET_OPTIONS = ("-u", "--user", "--wallet", "--address", "-w")
ZERO_HASHRATE_LIMIT = 3
HASHRATE_STARTUP_TIMEOUT_SECONDS = 90
HASHRATE_STALE_SECONDS = 90
KERNEL_HEALTH_INTERVAL_SECONDS = 15
MIN_VRAM_COVERAGE_PERCENT = 85.0
PERFORMANCE_FLOOR_RATIO = 0.25
TOOL_CACHE = Path("/var/cache/nvparadise/stress")


def int8_matrix_tool() -> Path:
    """Deploy the pinned INT8/FP16/BF16 matrix benchmark for the soak.

    The runtime soak tools come from the pinned core archive; this repo asset
    adds the integer tensor-core matrix path (``mma.sync`` INT8 with
    per-launch correctness validation) that the WMMA FP16 job does not cover.
    """
    source = (
        resources.files("nvparadise").joinpath("assets/tensor_bench.py").read_bytes()
    )
    cmp_driver.mkdir(TOOL_CACHE)
    script = TOOL_CACHE / "tensor_bench.py"
    cmp_driver.trusted(script)
    atomic_write(script, source, mode=0o755)
    return script


def _int8_matrix_passed(
    report: dict,
    status: int,
    *,
    target: int,
    bdf: str,
    baseline: float | None = None,
) -> bool:
    """Gate one INT8 matrix run: identity, correctness and the floor."""
    if status != 0 or not isinstance(report, dict) or report.get("passed") is not True:
        return False
    device = report.get("device")
    metrics = report.get("metrics")
    if (
        not isinstance(device, dict)
        or device.get("pci") != bdf
        or device.get("sms") != target
        or not isinstance(metrics, dict)
        or not isinstance(metrics.get("int8"), dict)
    ):
        return False
    rate = metrics["int8"].get("median_rate")
    if (
        isinstance(rate, bool)
        or not isinstance(rate, (int, float))
        or rate <= 0
        or (baseline is not None and rate < PERFORMANCE_FLOOR_RATIO * baseline)
    ):
        return False
    return True


@dataclass(frozen=True)
class StressProfile:
    sm_rounds: int
    fma_iterations: int
    fma_repeats: int
    tensor_iterations: int
    tensor_repeats: int
    memory_iterations: int
    memory_repeats: int
    memory_mib: int


PROFILES = {
    "quick": StressProfile(32, 4096, 1, 64, 32, 512, 2, 64),
    "balanced": StressProfile(256, 16384, 5, 512, 256, 4096, 4, 256),
    "endurance": StressProfile(1024, 32768, 10, 512, 1024, 8192, 8, 512),
}


class StressError(RuntimeError):
    pass


def _has_option(arguments: list[str], options: tuple[str, ...]) -> bool:
    found = False
    for index, value in enumerate(arguments):
        if value in options:
            if index + 1 >= len(arguments) or arguments[index + 1].startswith("-"):
                raise StressError(f"{value} is missing its value in jetski.json")
            if not arguments[index + 1].strip():
                raise StressError(f"{value} is empty in jetski.json")
            found = True
        if any(
            value.startswith(f"{option}=")
            for option in options
            if option.startswith("--")
        ):
            if not value.partition("=")[2].strip():
                raise StressError(f"{value.partition('=')[0]} is empty in jetski.json")
            found = True
    return found


def discover_jetski_workload(
    miner_path: Path = Path("/hive/miners/custom/jetski-miner/JETSKI-Miner"),
    config_path: Path = Path("/hive/miners/custom/jetski-miner/jetski.json"),
    runuser_paths: tuple[Path, ...] = (
        Path("/usr/sbin/runuser"),
        Path("/sbin/runuser"),
    ),
) -> list[str] | None:
    """Return a configured Hive PearlHash command, or None when absent."""
    try:
        if not miner_path.exists() and not config_path.exists():
            return None
        if not miner_path.is_file() or miner_path.is_symlink():
            raise StressError(f"unsafe JETSKI miner executable: {miner_path}")
        if not config_path.is_file() or config_path.is_symlink():
            raise StressError(f"unsafe JETSKI miner configuration: {config_path}")
        miner_info = miner_path.stat()
        config_info = config_path.stat()
    except OSError as error:
        raise StressError(f"cannot inspect the JETSKI workload: {error}") from error
    if (
        not stat.S_ISREG(miner_info.st_mode)
        or not miner_info.st_mode & stat.S_IXUSR
        or stat.S_IMODE(miner_info.st_mode) & 0o022
        or miner_info.st_uid == 0
    ):
        raise StressError(
            "JETSKI-Miner must be executable, non-root-owned, and not group/other writable"
        )
    if (
        not stat.S_ISREG(config_info.st_mode)
        or stat.S_IMODE(config_info.st_mode) & 0o022
        or not 0 < config_info.st_size <= 65_536
    ):
        raise StressError("jetski.json must be a small, protected regular file")
    try:
        username = pwd.getpwuid(miner_info.st_uid).pw_name
        document = json.loads(config_path.read_text(encoding="utf-8"))
    except (KeyError, OSError, UnicodeError, ValueError) as error:
        raise StressError(f"cannot validate the JETSKI workload: {error}") from error
    if not isinstance(document, dict) or document.get("schema") != 1:
        raise StressError("unsupported jetski.json schema")
    if str(document.get("algorithm", "")).lower() != "pearlhash":
        raise StressError("JETSKI qualification requires PearlHash")
    arguments = document.get("args")
    if (
        not isinstance(arguments, list)
        or not 1 <= len(arguments) <= 64
        or any(
            not isinstance(value, str)
            or not value
            or len(value) > 2_048
            or "\0" in value
            for value in arguments
        )
    ):
        raise StressError("jetski.json contains invalid workload arguments")
    algorithm = next(
        (
            arguments[index + 1].lower()
            for index, value in enumerate(arguments[:-1])
            if value in {"-a", "--algorithm"}
        ),
        None,
    )
    if algorithm != "pearlhash":
        raise StressError("JETSKI arguments do not select PearlHash")
    if not _has_option(arguments, JETSKI_WALLET_OPTIONS):
        raise StressError(
            "configure your own wallet or account in jetski.json "
            "with --user or --wallet before running the Hive workload"
        )
    runuser = next((path for path in runuser_paths if path.is_file()), None)
    if runuser is None:
        raise StressError("runuser is required to launch the Hive workload safely")
    runuser_info = runuser.stat()
    if (
        not stat.S_ISREG(runuser_info.st_mode)
        or runuser_info.st_uid != 0
        or stat.S_IMODE(runuser_info.st_mode) & 0o022
        or not runuser_info.st_mode & stat.S_IXUSR
    ):
        raise StressError(f"unsafe runuser executable: {runuser}")
    command = [str(runuser), "-u", username, "--", str(miner_path), *arguments]
    if "--no-auto-update" not in arguments:
        command.append("--no-auto-update")
    if "--no-telemetry" not in arguments:
        command.append("--no-telemetry")
    return command


def _hashrates(text: str) -> list[float]:
    """Return one representative rate per miner status line.

    JETSKI prints both an aggregate and a per-GPU value on the same refresh.
    Counting every token would turn two status refreshes into four samples and
    trip the three-sample no-progress limit too early.
    """
    clean = ANSI_ESCAPE.sub("", text)
    rates: list[float] = []
    for line in clean.splitlines():
        matches = list(HASHRATE.finditer(line))
        if not matches:
            continue
        values = [
            float(match.group("value"))
            * HASHRATE_MULTIPLIERS[match.group("unit").lower()]
            for match in matches
        ]
        rates.append(max(values))
    return rates


def _file_tail(stream, maximum: int = 16_384) -> str:
    stream.seek(0, os.SEEK_END)
    size = stream.tell()
    stream.seek(max(0, size - maximum))
    return stream.read().decode(errors="replace")


def _file_delta(stream, offset: int) -> tuple[str, int]:
    """Read append-only process output without relying on a shifting tail."""
    stream.seek(0, os.SEEK_END)
    size = stream.tell()
    if size < offset:
        offset = 0
    stream.seek(offset)
    return stream.read().decode(errors="replace"), size


def _complete_lines(pending: str, chunk: str) -> tuple[list[str], str]:
    combined = pending + chunk
    parts = combined.splitlines(keepends=True)
    if parts and not parts[-1].endswith(("\n", "\r")):
        pending = parts.pop()
    else:
        pending = ""
    return [part.rstrip("\r\n") for part in parts], pending


def _stop_process_group(
    process: subprocess.Popen, *, grace_seconds: int = 20
) -> tuple[int, bool]:
    try:
        os.killpg(process.pid, signal.SIGINT)
    except ProcessLookupError:
        return process.wait(timeout=1), True
    try:
        return process.wait(timeout=grace_seconds), True
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        return process.wait(timeout=10), False


def run_jetski_workload(
    argv: list[str],
    timeout_seconds: int,
    cuda_ordinal: int,
    zero_limit: int = ZERO_HASHRATE_LIMIT,
    *,
    bdf: str | None = None,
    kernel_baseline: list[str] | None = None,
) -> dict:
    """Run PearlHash and fail promptly after repeated zero-progress samples."""
    if not argv:
        return {"configured": False, "passed": None}
    started = time.monotonic()
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(cuda_ordinal)
    miner = next(
        (Path(value) for value in argv if Path(value).name == "JETSKI-Miner"), None
    )
    working_directory = str(miner.parent) if miner is not None else None
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        try:
            process = subprocess.Popen(
                argv,
                stdout=stdout,
                stderr=stderr,
                start_new_session=True,
                text=False,
                env=environment,
                cwd=working_directory,
            )
        except OSError as error:
            raise StressError(f"cannot start JETSKI qualification: {error}") from error

        deadline = started + timeout_seconds
        startup_timeout = min(
            HASHRATE_STARTUP_TIMEOUT_SECONDS,
            max(5.0, timeout_seconds / 4),
        )
        stale_timeout = min(
            HASHRATE_STALE_SECONDS,
            max(5.0, float(timeout_seconds)),
        )
        minimum_positive_samples = 1 if timeout_seconds < 30 else 3
        stdout_offset = 0
        stderr_offset = 0
        stdout_pending = ""
        stderr_pending = ""
        diagnostic_tail = ""
        status_samples = 0
        zero_samples = 0
        positive_hashrates: list[float] = []
        first_positive_at: float | None = None
        last_positive_at: float | None = None
        failure_markers: list[str] = []
        telemetry: list[dict] = []
        discovered_kernel_failures: list[str] = []
        early_failure: str | None = None
        timed_out = False
        graceful = False
        return_code: int | None = None
        next_health_check = started
        try:
            while True:
                now = time.monotonic()
                return_code = process.poll()
                stdout_chunk, stdout_offset = _file_delta(stdout, stdout_offset)
                stderr_chunk, stderr_offset = _file_delta(stderr, stderr_offset)
                stdout_lines, stdout_pending = _complete_lines(
                    stdout_pending, stdout_chunk
                )
                stderr_lines, stderr_pending = _complete_lines(
                    stderr_pending, stderr_chunk
                )
                if return_code is not None or now >= deadline:
                    if stdout_pending:
                        stdout_lines.append(stdout_pending)
                        stdout_pending = ""
                    if stderr_pending:
                        stderr_lines.append(stderr_pending)
                        stderr_pending = ""
                new_text = "\n".join((*stdout_lines, *stderr_lines))
                diagnostic_tail = (diagnostic_tail + "\n" + new_text)[-16_384:]
                rates = _hashrates(new_text)
                for value in rates:
                    status_samples += 1
                    if value > 0:
                        positive_hashrates.append(value)
                        zero_samples = 0
                        if first_positive_at is None:
                            first_positive_at = now
                        last_positive_at = now
                    else:
                        zero_samples += 1
                failure_markers = [
                    marker
                    for marker in JETSKI_FAILURE_MARKERS
                    if marker in diagnostic_tail.lower()
                ]
                if failure_markers:
                    early_failure = failure_markers[0]
                elif zero_samples >= zero_limit:
                    early_failure = f"{zero_samples} consecutive zero-hashrate samples"
                elif not status_samples and now - started >= startup_timeout:
                    early_failure = f"no hashrate status appeared within {startup_timeout:.0f} seconds"
                elif (
                    last_positive_at is not None
                    and now - last_positive_at >= stale_timeout
                ):
                    early_failure = (
                        f"hashrate progress was stale for {stale_timeout:.0f} seconds"
                    )

                if bdf is not None and now >= next_health_check and not early_failure:
                    sample = gpu_telemetry(bdf)
                    telemetry.append(sample)
                    if sample.get("available") is not True:
                        early_failure = (
                            "GPU telemetry became unavailable during PearlHash"
                        )
                    if kernel_baseline is not None and not early_failure:
                        try:
                            discovered_kernel_failures = new_kernel_failures(
                                kernel_baseline, kernel_log()
                            )
                        except StressError as error:
                            early_failure = str(error)
                        if discovered_kernel_failures:
                            early_failure = (
                                "kernel/GPU failure appeared during PearlHash"
                            )
                    next_health_check = now + KERNEL_HEALTH_INTERVAL_SECONDS
                if early_failure or return_code is not None:
                    break
                if now >= deadline:
                    timed_out = True
                    break
                time.sleep(1)
            if process.poll() is None:
                return_code, graceful = _stop_process_group(process)
        except KeyboardInterrupt:
            if process.poll() is None:
                _stop_process_group(process, grace_seconds=5)
            raise
        stdout_tail = _file_tail(stdout)
        stderr_tail = _file_tail(stderr)

    elapsed_seconds = time.monotonic() - started
    progress_fresh = (
        last_positive_at is not None
        and elapsed_seconds - (last_positive_at - started) < stale_timeout
    )
    passed = (
        timed_out
        and not early_failure
        and len(positive_hashrates) >= minimum_positive_samples
        and progress_fresh
        and not discovered_kernel_failures
    )
    return {
        "configured": True,
        "representative_workload": "jetski-pearlhash",
        "isolated_cuda_ordinal": cuda_ordinal,
        "timeout_seconds": timeout_seconds,
        "timed_out": timed_out,
        "graceful_timeout_stop": graceful,
        "cleanup_forced": timed_out and not graceful,
        "shutdown_warning": (
            "The workload required forced cleanup after completing its test window; "
            "this is not an SM failure when the post-workload CUDA suite passes."
            if timed_out and not graceful
            else None
        ),
        "return_code": return_code,
        "elapsed_seconds": round(elapsed_seconds, 3),
        "zero_hashrate_limit": zero_limit,
        "startup_timeout_seconds": startup_timeout,
        "stale_timeout_seconds": stale_timeout,
        "minimum_positive_samples": minimum_positive_samples,
        "status_samples": status_samples,
        "zero_hashrate_samples": zero_samples,
        "positive_hashrate_samples": len(positive_hashrates),
        "maximum_hashrate_hs": max(positive_hashrates, default=None),
        "progress_fresh_at_stop": progress_fresh,
        "positive_progress_seconds": (
            round(last_positive_at - first_positive_at, 3)
            if first_positive_at is not None and last_positive_at is not None
            else None
        ),
        "telemetry": telemetry,
        "new_kernel_failures": discovered_kernel_failures,
        "failure_markers": failure_markers,
        "early_failure": early_failure,
        "recommendation": (
            "Reduce to the previous stable SM target on the next cold boot. "
            "If no target has passed yet, restore native and investigate the "
            "driver or memory unlock; CUDA initialized but PearlHash made no progress."
            if early_failure
            else None
        ),
        "stdout_tail": stdout_tail,
        "stderr_tail": stderr_tail,
        "passed": passed,
    }


def kernel_log() -> list[str]:
    errors: list[str] = []
    try:
        journal = run(
            ["journalctl", "-k", "-b", "--no-pager", "-o", "short-iso"],
            timeout=60,
            check=False,
        )
        if journal.returncode == 0 and journal.stdout.strip():
            return journal.stdout.splitlines()
        errors.append((journal.stderr or journal.stdout or "journalctl failed").strip())
    except HostError as error:
        errors.append(str(error))
    try:
        dmesg = run(["dmesg", "--time-format", "iso"], timeout=60, check=False)
        if dmesg.returncode == 0 and dmesg.stdout.strip():
            return dmesg.stdout.splitlines()
        errors.append((dmesg.stderr or dmesg.stdout or "dmesg failed").strip())
    except HostError as error:
        errors.append(str(error))
    raise StressError(
        "kernel log is unavailable; cannot monitor GPU Xid failures: "
        + "; ".join(errors)
    )


def new_kernel_failures(before: list[str], after: list[str]) -> list[str]:
    remaining = Counter(after)
    remaining.subtract(Counter(before))
    added = []
    if before and before[-1] not in after:
        added.append(
            "Kernel log continuity lost; GPU faults cannot be excluded after log truncation or rotation"
        )
    for line in after:
        if remaining[line] > 0:
            remaining[line] -= 1
            if any(marker.lower() in line.lower() for marker in FAILURE_MARKERS):
                added.append(line)
    return added


def _parse_json_tool(command: list[str], timeout: int) -> tuple[dict, int, str]:
    try:
        completed = run(command, timeout=timeout, check=False)
    except HostError as error:
        return {"passed": False, "tool_error": str(error)}, 1, str(error)
    try:
        report = json.loads(completed.stdout)
    except (TypeError, ValueError):
        detail = (completed.stderr or completed.stdout)[-4000:].strip()
        return (
            {
                "passed": False,
                "tool_error": f"{Path(command[1]).name} did not emit JSON: {detail}",
            },
            completed.returncode or 1,
            detail,
        )
    if not isinstance(report, dict):
        detail = f"{Path(command[1]).name} emitted JSON that is not an object"
        return (
            {"passed": False, "tool_error": detail},
            completed.returncode or 1,
            detail,
        )
    return report, completed.returncode, completed.stderr[-4000:]


def _cuda_section(report: dict) -> dict:
    cuda = report.get("cuda")
    return cuda if isinstance(cuda, dict) else {}


def _sample_count(report: dict) -> int:
    samples = report.get("samples")
    return len(samples) if isinstance(samples, list) else 0


def _cuda_bdf(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    candidate = value.strip().lower()
    long_domain = re.fullmatch(
        r"([0-9a-f]{8}):([0-9a-f]{2}):([0-9a-f]{2})\.([0-7])",
        candidate,
    )
    if long_domain:
        if long_domain.group(1) != "00000000":
            return None
        candidate = (
            f"0000:{long_domain.group(2)}:{long_domain.group(3)}.{long_domain.group(4)}"
        )
    try:
        return normalize_bdf(candidate)
    except HostError:
        return None


def _cuda_identity_matches(
    report: dict,
    *,
    target: int,
    bdf: str,
    cuda_ordinal: int | None = None,
) -> bool:
    cuda = _cuda_section(report)
    return (
        cuda.get("reported_sms") == target
        and _cuda_bdf(cuda.get("pci_bus_id")) == bdf
        and (cuda_ordinal is None or cuda.get("cuda_ordinal") == cuda_ordinal)
    )


def _positive_metric(report: dict, name: str) -> float | None:
    value = report.get(name)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        numeric = float(value)
        if numeric > 0 and numeric < float("inf"):
            return numeric
    return None


def _benchmark_passed(
    report: dict,
    status: int,
    *,
    target: int,
    bdf: str,
    cuda_ordinal: int,
    repeats: int,
    metric: str,
    baseline: float | None = None,
) -> bool:
    value = _positive_metric(report, metric)
    return (
        status == 0
        and report.get("passed") is True
        and _cuda_identity_matches(
            report,
            target=target,
            bdf=bdf,
            cuda_ordinal=cuda_ordinal,
        )
        and _sample_count(report) == repeats
        and value is not None
        and (baseline is None or value >= baseline * PERFORMANCE_FLOOR_RATIO)
    )


def _sm_probe_passed(
    report: dict,
    status: int,
    *,
    target: int,
    bdf: str,
    minimum_rounds: int,
    cuda_ordinal: int | None = None,
) -> bool:
    cuda = _cuda_section(report)
    return (
        status == 0
        and report.get("passed") is True
        and _cuda_identity_matches(
            report,
            target=target,
            bdf=bdf,
            cuda_ordinal=cuda_ordinal,
        )
        and cuda.get("observed_sms") == target
        and cuda.get("arithmetic_errors") == 0
        and isinstance(cuda.get("checked_threads"), int)
        and cuda["checked_threads"] > 0
        and isinstance(cuda.get("rounds"), int)
        and cuda["rounds"] >= minimum_rounds
    )


def _vram_sweep_passed(
    report: dict,
    status: int,
    *,
    target: int,
    bdf: str,
    cuda_ordinal: int,
) -> bool:
    patterns = report.get("patterns")
    coverage = report.get("advertised_coverage_percent")
    counts = [
        report.get(key)
        for key in ("advertised_bytes", "tested_bytes", "desired_test_bytes")
    ]
    if any(type(value) is not int or value <= 0 for value in counts):
        return False
    advertised, tested, desired = counts
    return (
        status == 0
        and report.get("passed") is True
        and _cuda_identity_matches(
            report,
            target=target,
            bdf=bdf,
            cuda_ordinal=cuda_ordinal,
        )
        and report.get("allocation_complete") is True
        and report.get("allocation_error") is None
        and not report.get("cleanup_errors")
        and tested <= advertised
        and 0 <= desired - tested < 64 * 1024**2
        and type(coverage) in (int, float)
        and math.isfinite(coverage)
        and tested * 100 / advertised >= MIN_VRAM_COVERAGE_PERCENT
        and math.isclose(coverage, tested * 100 / advertised, rel_tol=0, abs_tol=0.0005)
        and isinstance(patterns, list)
        and len(patterns) == 2
        and all(
            isinstance(pattern, dict)
            and pattern.get("passed") is True
            and pattern.get("mismatched_words") == 0
            and pattern.get("verified_bytes") == tested
            and pattern.get("byte_pattern") == expected
            for pattern, expected in zip(patterns, ("0xa5", "0x5a"))
        )
    )


def gpu_telemetry(bdf: str) -> dict:
    temperatures = thermals.vram_temperatures(bdf)
    memory = {"vram_temperatures": temperatures} if temperatures else {}
    fields = (
        "temperature.gpu",
        "power.draw",
        "clocks.sm",
        "clocks.mem",
        "memory.used",
        "pstate",
    )
    try:
        completed = run(
            [
                "nvidia-smi",
                "--id",
                bdf,
                f"--query-gpu={','.join(fields)}",
                "--format=csv,noheader,nounits",
            ],
            timeout=20,
            check=False,
        )
    except HostError as error:
        return {**memory, "available": False, "error": str(error)}
    if completed.returncode or not completed.stdout.strip():
        return {
            **memory,
            "available": False,
            "error": (completed.stderr or completed.stdout).strip()[-1000:],
        }
    values = [value.strip() for value in completed.stdout.splitlines()[0].split(",")]
    if len(values) != len(fields):
        return {
            **memory,
            "available": False,
            "error": "unexpected nvidia-smi telemetry output",
        }
    sample: dict[str, object] = {**memory, "available": True}
    for name, value in zip(fields, values):
        key = name.replace(".", "_")
        try:
            sample[key] = float(value)
        except ValueError:
            sample[key] = value
    sample["sampled_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    return sample


def run_builtin_soak(
    *,
    sm_command: list[str],
    fma_command: list[str],
    tensor_command: list[str],
    memory_command: list[str],
    int8_command: list[str] | None = None,
    target: int,
    bdf: str,
    cuda_ordinal: int,
    duration_seconds: int,
    kernel_baseline: list[str],
    baseline_metrics: dict[str, float],
) -> dict:
    """Continuously alternate compute, tensor, and miner-shaped memory work."""
    if duration_seconds <= 0:
        return {
            "configured": False,
            "kind": "offline-cuda-sm-fma-wmma-memory-mix",
            "requested_seconds": duration_seconds,
            "passed": None,
        }

    started = time.monotonic()
    deadline = started + duration_seconds
    cycles = 0
    sm_rounds = int(sm_command[sm_command.index("--rounds") + 1])
    fma_repeats = int(fma_command[fma_command.index("--repeats") + 1])
    tensor_repeats = int(tensor_command[tensor_command.index("--repeats") + 1])
    memory_repeats = int(memory_command[memory_command.index("--repeats") + 1])
    telemetry = [gpu_telemetry(bdf)]
    last_sm: dict = {}
    last_fma: dict = {}
    last_tensor: dict = {}
    last_memory: dict = {}
    last_int8: dict = {}
    error: str | None = None
    discovered_kernel_failures: list[str] = []
    next_health_check = started + KERNEL_HEALTH_INTERVAL_SECONDS

    if telemetry[0].get("available") is not True:
        error = "GPU telemetry was unavailable before the offline soak"

    while error is None and time.monotonic() < deadline:
        last_sm, sm_status, sm_stderr = _parse_json_tool(
            sm_command, timeout=max(300, sm_rounds * 3)
        )
        if not _sm_probe_passed(
            last_sm,
            sm_status,
            target=target,
            bdf=bdf,
            minimum_rounds=sm_rounds,
            cuda_ordinal=cuda_ordinal,
        ):
            error = f"SM arithmetic failed during soak: {sm_stderr or last_sm}"
            break

        last_fma, fma_status, fma_stderr = _parse_json_tool(
            fma_command, timeout=max(300, fma_repeats * 60)
        )
        if not _benchmark_passed(
            last_fma,
            fma_status,
            target=target,
            bdf=bdf,
            cuda_ordinal=cuda_ordinal,
            repeats=fma_repeats,
            metric="median_tflops",
            baseline=baseline_metrics.get("fma"),
        ):
            error = f"FP32 FMA work failed during soak: {fma_stderr or last_fma}"
            break

        last_tensor, tensor_status, tensor_stderr = _parse_json_tool(
            tensor_command, timeout=max(300, tensor_repeats * 3)
        )
        if not _benchmark_passed(
            last_tensor,
            tensor_status,
            target=target,
            bdf=bdf,
            cuda_ordinal=cuda_ordinal,
            repeats=tensor_repeats,
            metric="median_tflops",
            baseline=baseline_metrics.get("tensor"),
        ):
            error = (
                f"WMMA tensor work failed during soak: {tensor_stderr or last_tensor}"
            )
            break

        if int8_command is not None:
            last_int8, int8_status, int8_stderr = _parse_json_tool(
                int8_command, timeout=300
            )
            if not _int8_matrix_passed(
                last_int8,
                int8_status,
                target=target,
                bdf=bdf,
                baseline=baseline_metrics.get("int8"),
            ):
                error = (
                    "INT8 tensor matrix work failed during soak: "
                    f"{int8_stderr or last_int8}"
                )
                break

        last_memory, memory_status, memory_stderr = _parse_json_tool(
            memory_command, timeout=max(300, memory_repeats * 60)
        )
        if not _benchmark_passed(
            last_memory,
            memory_status,
            target=target,
            bdf=bdf,
            cuda_ordinal=cuda_ordinal,
            repeats=memory_repeats,
            metric="median_effective_gib_per_second",
            baseline=baseline_metrics.get("memory"),
        ):
            error = (
                "random-memory/integer work failed during soak: "
                f"{memory_stderr or last_memory}"
            )
            break

        cycles += 1
        now = time.monotonic()
        if now >= next_health_check:
            sample = gpu_telemetry(bdf)
            telemetry.append(sample)
            if sample.get("available") is not True:
                error = "GPU telemetry became unavailable during the offline soak"
                break
            try:
                discovered_kernel_failures = new_kernel_failures(
                    kernel_baseline, kernel_log()
                )
            except StressError as log_error:
                error = str(log_error)
                break
            if discovered_kernel_failures:
                error = "kernel/GPU failure appeared during the soak"
                break
            next_health_check = now + KERNEL_HEALTH_INTERVAL_SECONDS

    final_telemetry = gpu_telemetry(bdf)
    telemetry.append(final_telemetry)
    if error is None and final_telemetry.get("available") is not True:
        error = "GPU telemetry was unavailable after the offline soak"
    elapsed = time.monotonic() - started
    passed = error is None and cycles > 0 and elapsed >= duration_seconds
    int8_metrics = (last_int8.get("metrics") or {}).get("int8") or {}
    return {
        "configured": True,
        "kind": "offline-cuda-sm-fma-wmma-memory-mix",
        "requested_seconds": duration_seconds,
        "elapsed_seconds": round(elapsed, 3),
        "cycles": cycles,
        "sm_arithmetic_rounds": cycles * sm_rounds,
        "fp32_fma_measured_launches": cycles * fma_repeats,
        "last_median_fp32_tflops": last_fma.get("median_tflops"),
        "wmma_launches": cycles * tensor_repeats,
        "last_median_tensor_tflops": last_tensor.get("median_tflops"),
        "int8_matrix_runs": cycles if int8_command is not None else 0,
        "last_median_int8_tops": int8_metrics.get("median_rate"),
        "memory_mix_measured_launches": cycles * memory_repeats,
        "last_median_effective_gib_per_second": last_memory.get(
            "median_effective_gib_per_second"
        ),
        "telemetry": telemetry,
        "minimum_performance_ratio": PERFORMANCE_FLOOR_RATIO,
        "new_kernel_failures": discovered_kernel_failures,
        "error": error,
        "passed": passed,
    }


def run_stress(
    *,
    install_root: Path,
    results_root: Path,
    bdf: str,
    target: int,
    profile_name: str,
    workload: list[str] | None = None,
    duration_seconds: int = 600,
    int8_tool: Path | None = None,
) -> dict:
    if profile_name not in PROFILES:
        raise StressError(f"unknown stress profile: {profile_name}")
    profile = PROFILES[profile_name]
    bdf = normalize_bdf(bdf)
    started = dt.datetime.now(dt.timezone.utc)
    before = kernel_log()
    cuda_ordinal: int | None = None

    def runtime_tool(branded: str, legacy: str) -> Path:
        path = install_root / "tools" / branded
        return path if path.is_file() else install_root / "tools" / legacy

    sm_command = [
        "/usr/bin/python3",
        str(runtime_tool("nvparadise_sm_probe.py", "sm_probe.py")),
        "--pci",
        bdf,
        "--execute",
        "--rounds",
        str(profile.sm_rounds),
        "--expect-sm",
        str(target),
        "--json",
    ]
    sm_report, sm_status, sm_stderr = _parse_json_tool(
        sm_command, timeout=max(300, profile.sm_rounds * 3)
    )
    sm_cuda = _cuda_section(sm_report)
    sm_passed = _sm_probe_passed(
        sm_report,
        sm_status,
        target=target,
        bdf=bdf,
        minimum_rounds=profile.sm_rounds,
    )

    if sm_passed:
        cuda_ordinal = sm_cuda.get("cuda_ordinal")
        if not isinstance(cuda_ordinal, int) or cuda_ordinal < 0:
            fma_report, fma_status, fma_stderr = (
                {"passed": False, "tool_error": "SM probe omitted the CUDA ordinal"},
                1,
                "SM probe omitted the CUDA ordinal",
            )
            tensor_report, tensor_status, tensor_stderr = (
                {"passed": False, "tool_error": "SM probe omitted the CUDA ordinal"},
                1,
                "SM probe omitted the CUDA ordinal",
            )
            memory_report, memory_status, memory_stderr = (
                {"passed": False, "tool_error": "SM probe omitted the CUDA ordinal"},
                1,
                "SM probe omitted the CUDA ordinal",
            )
            vram_report, vram_status, vram_stderr = (
                {"passed": False, "tool_error": "SM probe omitted the CUDA ordinal"},
                1,
                "SM probe omitted the CUDA ordinal",
            )
        else:
            fma_command = [
                "/usr/bin/python3",
                str(runtime_tool("nvparadise_fma_benchmark.py", "sm_fma_benchmark.py")),
                "--device",
                str(cuda_ordinal),
                "--execute",
                "--iterations",
                str(profile.fma_iterations),
                "--repeats",
                str(profile.fma_repeats),
                "--telemetry",
                "--json",
            ]
            fma_report, fma_status, fma_stderr = _parse_json_tool(
                fma_command, timeout=max(300, profile.fma_repeats * 60)
            )
            fma_passed = _benchmark_passed(
                fma_report,
                fma_status,
                target=target,
                bdf=bdf,
                cuda_ordinal=cuda_ordinal,
                repeats=profile.fma_repeats,
                metric="median_tflops",
            )
            tensor_command = [
                "/usr/bin/python3",
                str(
                    runtime_tool(
                        "nvparadise_tensor_benchmark.py", "tensor_core_benchmark.py"
                    )
                ),
                "--device",
                str(cuda_ordinal),
                "--execute",
                "--iterations",
                str(profile.tensor_iterations),
                "--repeats",
                str(profile.tensor_repeats),
                "--json",
            ]
            if fma_passed:
                tensor_report, tensor_status, tensor_stderr = _parse_json_tool(
                    tensor_command, timeout=max(300, profile.tensor_repeats * 3)
                )
            else:
                tensor_report, tensor_status, tensor_stderr = (
                    {"passed": False, "skipped": "FP32 FMA probe failed"},
                    1,
                    "",
                )
            tensor_passed = _benchmark_passed(
                tensor_report,
                tensor_status,
                target=target,
                bdf=bdf,
                cuda_ordinal=cuda_ordinal,
                repeats=profile.tensor_repeats,
                metric="median_tflops",
            )
            memory_command = [
                "/usr/bin/python3",
                str(
                    runtime_tool("nvparadise_memory_mix.py", "nvparadise_memory_mix.py")
                ),
                "--device",
                str(cuda_ordinal),
                "--execute",
                "--iterations",
                str(profile.memory_iterations),
                "--repeats",
                str(profile.memory_repeats),
                "--working-set-mib",
                str(profile.memory_mib),
                "--json",
            ]
            if tensor_passed:
                memory_report, memory_status, memory_stderr = _parse_json_tool(
                    memory_command, timeout=max(300, profile.memory_repeats * 60)
                )
            else:
                memory_report, memory_status, memory_stderr = (
                    {"passed": False, "skipped": "WMMA tensor probe failed"},
                    1,
                    "",
                )
            memory_ready = _benchmark_passed(
                memory_report,
                memory_status,
                target=target,
                bdf=bdf,
                cuda_ordinal=cuda_ordinal,
                repeats=profile.memory_repeats,
                metric="median_effective_gib_per_second",
            )
            vram_command = [
                "/usr/bin/python3",
                str(
                    runtime_tool("nvparadise_memory_mix.py", "nvparadise_memory_mix.py")
                ),
                "--device",
                str(cuda_ordinal),
                "--execute",
                "--vram-sweep",
                "--json",
            ]
            if memory_ready:
                vram_report, vram_status, vram_stderr = _parse_json_tool(
                    vram_command, timeout=900
                )
            else:
                vram_report, vram_status, vram_stderr = (
                    {"passed": False, "skipped": "bounded memory/hash mix failed"},
                    1,
                    "",
                )
    else:
        fma_report, fma_status, fma_stderr = (
            {"passed": False, "skipped": "SM execution probe failed"},
            1,
            "",
        )
        tensor_report, tensor_status, tensor_stderr = (
            {"passed": False, "skipped": "SM execution probe failed"},
            1,
            "",
        )
        memory_report, memory_status, memory_stderr = (
            {"passed": False, "skipped": "SM execution probe failed"},
            1,
            "",
        )
        vram_report, vram_status, vram_stderr = (
            {"passed": False, "skipped": "SM execution probe failed"},
            1,
            "",
        )
    fma_passed = bool(
        isinstance(cuda_ordinal, int)
        and _benchmark_passed(
            fma_report,
            fma_status,
            target=target,
            bdf=bdf,
            cuda_ordinal=cuda_ordinal,
            repeats=profile.fma_repeats,
            metric="median_tflops",
        )
    )
    tensor_cuda = _cuda_section(tensor_report)
    tensor_passed = bool(
        isinstance(cuda_ordinal, int)
        and _benchmark_passed(
            tensor_report,
            tensor_status,
            target=target,
            bdf=bdf,
            cuda_ordinal=cuda_ordinal,
            repeats=profile.tensor_repeats,
            metric="median_tflops",
        )
    )
    int8_command = [
        "/usr/bin/python3",
        str(int8_tool if int8_tool is not None else int8_matrix_tool()),
        "--pci",
        bdf,
    ]
    if tensor_passed:
        int8_report, int8_status, int8_stderr = _parse_json_tool(
            int8_command, timeout=300
        )
    else:
        int8_report, int8_status, int8_stderr = (
            {"passed": False, "skipped": "WMMA tensor probe failed"},
            1,
            "",
        )
    int8_passed = _int8_matrix_passed(int8_report, int8_status, target=target, bdf=bdf)
    memory_cuda = _cuda_section(memory_report)
    memory_passed = bool(
        isinstance(cuda_ordinal, int)
        and _benchmark_passed(
            memory_report,
            memory_status,
            target=target,
            bdf=bdf,
            cuda_ordinal=cuda_ordinal,
            repeats=profile.memory_repeats,
            metric="median_effective_gib_per_second",
        )
    )
    vram_cuda = _cuda_section(vram_report)
    vram_passed = bool(
        isinstance(cuda_ordinal, int)
        and _vram_sweep_passed(
            vram_report,
            vram_status,
            target=target,
            bdf=bdf,
            cuda_ordinal=cuda_ordinal,
        )
    )
    if (
        sm_passed
        and fma_passed
        and tensor_passed
        and int8_passed
        and memory_passed
        and vram_passed
    ):
        if workload:
            soak_report = {
                "configured": False,
                "passed": None,
                "skipped": "real PearlHash qualification is available",
            }
            workload_report = run_jetski_workload(
                workload,
                timeout_seconds=duration_seconds,
                cuda_ordinal=cuda_ordinal,
                bdf=bdf,
                kernel_baseline=before,
            )
        else:
            soak_report = run_builtin_soak(
                sm_command=sm_command,
                fma_command=fma_command,
                tensor_command=tensor_command,
                memory_command=memory_command,
                int8_command=int8_command,
                target=target,
                bdf=bdf,
                cuda_ordinal=cuda_ordinal,
                duration_seconds=duration_seconds,
                kernel_baseline=before,
                baseline_metrics={
                    "fma": float(fma_report["median_tflops"]),
                    "tensor": float(tensor_report["median_tflops"]),
                    "int8": float(int8_report["metrics"]["int8"]["median_rate"]),
                    "memory": float(memory_report["median_effective_gib_per_second"]),
                },
            )
            workload_report = {
                "configured": False,
                "passed": None,
                "skipped": "JETSKI PearlHash is not installed; used the offline CUDA soak",
            }
    else:
        soak_report = {
            "configured": not bool(workload),
            "passed": False,
            "skipped": "initial SM, FP32 FMA, tensor, INT8, or memory-mix probe failed",
        }
        workload_report = {
            "configured": bool(workload),
            "passed": False,
            "skipped": "initial CUDA or full-VRAM qualification failed",
        }
    qualification = workload_report if workload else soak_report
    qualification_passed = qualification["passed"] is True or (
        duration_seconds == 0 and qualification["passed"] is None
    )
    if (
        sm_passed
        and fma_passed
        and tensor_passed
        and memory_passed
        and vram_passed
        and qualification_passed
    ):
        post_report, post_status, post_stderr = _parse_json_tool(
            sm_command, timeout=max(300, profile.sm_rounds * 3)
        )
        post_sm_passed = _sm_probe_passed(
            post_report,
            post_status,
            target=target,
            bdf=bdf,
            minimum_rounds=profile.sm_rounds,
            cuda_ordinal=cuda_ordinal,
        )
        if post_sm_passed:
            post_fma_report, post_fma_status, post_fma_stderr = _parse_json_tool(
                fma_command, timeout=max(300, profile.fma_repeats * 60)
            )
        else:
            post_fma_report, post_fma_status, post_fma_stderr = (
                {"passed": False, "skipped": "post-workload SM execution failed"},
                1,
                "",
            )
        post_fma_passed = _benchmark_passed(
            post_fma_report,
            post_fma_status,
            target=target,
            bdf=bdf,
            cuda_ordinal=cuda_ordinal,
            repeats=profile.fma_repeats,
            metric="median_tflops",
            baseline=float(fma_report["median_tflops"]),
        )
        if post_fma_passed:
            post_tensor_report, post_tensor_status, post_tensor_stderr = (
                _parse_json_tool(
                    tensor_command, timeout=max(300, profile.tensor_repeats * 3)
                )
            )
        else:
            post_tensor_report, post_tensor_status, post_tensor_stderr = (
                {"passed": False, "skipped": "post-workload FP32 FMA failed"},
                1,
                "",
            )
        post_tensor_passed = _benchmark_passed(
            post_tensor_report,
            post_tensor_status,
            target=target,
            bdf=bdf,
            cuda_ordinal=cuda_ordinal,
            repeats=profile.tensor_repeats,
            metric="median_tflops",
            baseline=float(tensor_report["median_tflops"]),
        )
        if post_tensor_passed:
            post_int8_report, post_int8_status, post_int8_stderr = _parse_json_tool(
                int8_command, timeout=300
            )
        else:
            post_int8_report, post_int8_status, post_int8_stderr = (
                {"passed": False, "skipped": "post-workload WMMA tensor work failed"},
                1,
                "",
            )
        post_int8_passed = _int8_matrix_passed(
            post_int8_report,
            post_int8_status,
            target=target,
            bdf=bdf,
            baseline=float(int8_report["metrics"]["int8"]["median_rate"]),
        )
        if post_int8_passed:
            post_memory_report, post_memory_status, post_memory_stderr = (
                _parse_json_tool(
                    memory_command, timeout=max(300, profile.memory_repeats * 60)
                )
            )
        else:
            post_memory_report, post_memory_status, post_memory_stderr = (
                {"passed": False, "skipped": "post-workload INT8 matrix work failed"},
                1,
                "",
            )
        post_memory_passed = _benchmark_passed(
            post_memory_report,
            post_memory_status,
            target=target,
            bdf=bdf,
            cuda_ordinal=cuda_ordinal,
            repeats=profile.memory_repeats,
            metric="median_effective_gib_per_second",
            baseline=float(memory_report["median_effective_gib_per_second"]),
        )
    else:
        post_report, post_status, post_stderr = (
            {"passed": False, "skipped": "qualification did not pass"},
            1,
            "",
        )
        post_fma_report, post_fma_status, post_fma_stderr = (
            {"passed": False, "skipped": "qualification did not pass"},
            1,
            "",
        )
        post_tensor_report, post_tensor_status, post_tensor_stderr = (
            {"passed": False, "skipped": "qualification did not pass"},
            1,
            "",
        )
        post_int8_report, post_int8_status, post_int8_stderr = (
            {"passed": False, "skipped": "qualification did not pass"},
            1,
            "",
        )
        post_memory_report, post_memory_status, post_memory_stderr = (
            {"passed": False, "skipped": "qualification did not pass"},
            1,
            "",
        )
        post_sm_passed = False
        post_fma_passed = False
        post_tensor_passed = False
        post_int8_passed = False
        post_memory_passed = False

    post_probe_passed = (
        post_sm_passed
        and post_fma_passed
        and post_tensor_passed
        and post_int8_passed
        and post_memory_passed
    )

    after = kernel_log()
    kernel_failures = new_kernel_failures(before, after)
    passed = (
        sm_passed
        and fma_passed
        and tensor_passed
        and int8_passed
        and memory_passed
        and vram_passed
        and qualification_passed
        and post_probe_passed
        and not kernel_failures
    )
    report = {
        "schema": "nvparadise.stress-result.v7",
        "started_utc": started.isoformat(),
        "finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "pci": bdf,
        "target_sm": target,
        "cuda_ordinal": cuda_ordinal,
        "profile": profile_name,
        "qualification_policy": {
            "duration_seconds": duration_seconds,
            "minimum_vram_coverage_percent": MIN_VRAM_COVERAGE_PERCENT,
            "minimum_soak_performance_ratio": PERFORMANCE_FLOOR_RATIO,
            "requires_post_workload_cuda_suite": True,
        },
        "passed": passed,
        "checks": {
            "sm_execution": {
                "passed": sm_passed,
                "exit_status": sm_status,
                "reported_sms": sm_cuda.get("reported_sms"),
                "observed_sms": sm_cuda.get("observed_sms"),
                "arithmetic_errors": sm_cuda.get("arithmetic_errors"),
                "validation_errors": sm_cuda.get("validation_errors"),
                "invalid_sm_records": sm_cuda.get("invalid_sm_records"),
                "unwritten_records": sm_cuda.get("unwritten_records"),
                "error_samples": sm_cuda.get("error_samples", []),
                "errors_by_observed_sm": sm_cuda.get("errors_by_observed_sm", {}),
                "probe_error": sm_report.get("probe_error"),
                "cleanup_errors": sm_report.get("cleanup_errors", []),
                "checked_threads": sm_cuda.get("checked_threads"),
                "stderr": sm_stderr,
            },
            "tensor_core": {
                "passed": tensor_passed,
                "exit_status": tensor_status,
                "reported_sms": tensor_cuda.get("reported_sms"),
                "median_tflops": tensor_report.get("median_tflops"),
                "sample_count": _sample_count(tensor_report),
                "stderr": tensor_stderr,
            },
            "int8_matrix": {
                "passed": int8_passed,
                "exit_status": int8_status,
                "reported_sms": (int8_report.get("device") or {}).get("sms"),
                "median_int8_tops": (
                    (int8_report.get("metrics") or {}).get("int8") or {}
                ).get("median_rate"),
                "stderr": int8_stderr,
            },
            "scalar_fp32": {
                "passed": fma_passed,
                "exit_status": fma_status,
                "reported_sms": _cuda_section(fma_report).get("reported_sms"),
                "median_tflops": fma_report.get("median_tflops"),
                "sample_count": _sample_count(fma_report),
                "stderr": fma_stderr,
            },
            "memory_hash_mix": {
                "passed": memory_passed,
                "exit_status": memory_status,
                "reported_sms": memory_cuda.get("reported_sms"),
                "median_effective_gib_per_second": memory_report.get(
                    "median_effective_gib_per_second"
                ),
                "sample_count": _sample_count(memory_report),
                "working_set_mib": profile.memory_mib,
                "stderr": memory_stderr,
            },
            "vram_sweep": {
                "passed": vram_passed,
                "exit_status": vram_status,
                "reported_sms": vram_cuda.get("reported_sms"),
                "advertised_bytes": vram_report.get("advertised_bytes"),
                "tested_bytes": vram_report.get("tested_bytes"),
                "advertised_coverage_percent": vram_report.get(
                    "advertised_coverage_percent"
                ),
                "patterns": vram_report.get("patterns"),
                "allocation_error": vram_report.get("allocation_error"),
                "stderr": vram_stderr,
            },
            "cuda_soak": soak_report,
            "representative_workload": workload_report,
            "post_qualification_sm_execution": {
                "passed": post_sm_passed,
                "exit_status": post_status,
                "reported_sms": _cuda_section(post_report).get("reported_sms"),
                "observed_sms": _cuda_section(post_report).get("observed_sms"),
                "arithmetic_errors": _cuda_section(post_report).get(
                    "arithmetic_errors"
                ),
                "error_samples": _cuda_section(post_report).get("error_samples", []),
                "validation_errors": _cuda_section(post_report).get(
                    "validation_errors"
                ),
                "invalid_sm_records": _cuda_section(post_report).get(
                    "invalid_sm_records"
                ),
                "unwritten_records": _cuda_section(post_report).get(
                    "unwritten_records"
                ),
                "errors_by_observed_sm": _cuda_section(post_report).get(
                    "errors_by_observed_sm", {}
                ),
                "probe_error": post_report.get("probe_error"),
                "cleanup_errors": post_report.get("cleanup_errors", []),
                "stderr": post_stderr,
            },
            "post_qualification_scalar_fp32": {
                "passed": post_fma_passed,
                "exit_status": post_fma_status,
                "median_tflops": post_fma_report.get("median_tflops"),
                "sample_count": _sample_count(post_fma_report),
                "stderr": post_fma_stderr,
            },
            "post_qualification_tensor_core": {
                "passed": post_tensor_passed,
                "exit_status": post_tensor_status,
                "median_tflops": post_tensor_report.get("median_tflops"),
                "sample_count": _sample_count(post_tensor_report),
                "stderr": post_tensor_stderr,
            },
            "post_qualification_int8_matrix": {
                "passed": post_int8_passed,
                "exit_status": post_int8_status,
                "median_int8_tops": (
                    (post_int8_report.get("metrics") or {}).get("int8") or {}
                ).get("median_rate"),
                "stderr": post_int8_stderr,
            },
            "post_qualification_memory_hash_mix": {
                "passed": post_memory_passed,
                "exit_status": post_memory_status,
                "median_effective_gib_per_second": post_memory_report.get(
                    "median_effective_gib_per_second"
                ),
                "sample_count": _sample_count(post_memory_report),
                "stderr": post_memory_stderr,
            },
            "kernel": {"passed": not kernel_failures, "new_failures": kernel_failures},
        },
        "limitations": [
            *(
                []
                if workload
                else [
                    "No validated JETSKI installation was found, so PearlHash-specific "
                    "progress was not qualified."
                ]
            ),
            "The CUDA checks cover SM arithmetic, FP32 FMA, WMMA, a large "
            "random-memory/integer mix, a two-pattern sweep of nearly all "
            "allocatable VRAM, telemetry, and Xid monitoring.",
            "The reference SM126 topology previously passed CUDA/WMMA but failed PearlHash with Xid 109.",
            "Stability is specific to this die, power, thermals, clocks, driver, and workload.",
        ],
    }
    pci_tag = bdf.replace(":", "-").replace(".", "-")
    filename = (
        f"{started.strftime('%Y%m%dT%H%M%SZ')}-{pci_tag}-sm{target}-{profile_name}.json"
    )
    write_json(results_root / filename, report)
    report["result_path"] = str(results_root / filename)
    return report
