"""Pinned, per-card 170tune adapter; no installer, boot services or unlock setup."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from . import tuning_runtime
from .cmp_driver import mkdir, trusted
from .files import atomic_write_text, sha256_file
from .host import HostError, gpu_client_processes, normalize_bdf, require_root

COMMIT = "5eb4775063b6cc055607ee5affecd210b13f0156"
SOURCE = "https://github.com/cachenetics/170tune"
ARCHIVE_URL = f"https://codeload.github.com/cachenetics/170tune/tar.gz/{COMMIT}"
ARCHIVE_SHA256 = "5b98b1be26495392c9d37ae8cb83e53a96001b12690292537b5db44bfea3e841"
DEFAULT_CACHE = Path("/var/lib/nvparadise/170tune")
REVISION = "adapter-v1"
ACTIONS = {
    "preflight",
    "status",
    "apply",
    "reset",
    "snapshot-stock",
    "mclk-status",
    "mclk-gate",
    "hbm-gate",
    "hbm-stock",
}
HELPERS = {
    "NVML": "nvml_oc",
    "HBM_MCLK": "hbm_mclk",
    "FBPA_REGS": "fbpa_regs",
    "SELFTEST": "gpu_selftest",
    "COMPUTE": "compute_check",
    "CTXPROBE": "ctx_probe",
    "OCEFF": "oc_eff",
    "OCAPPLY": "170hx-oc",
}
FIELDS = {
    "RC",
    "RFC",
    "RAS",
    "RP",
    "RD_RCD",
    "WR_RCD",
    "WR",
    "FAW",
    "RRD",
    "W2R_BUS",
    "R2W_BUS",
    "REFRESH",
}
# Private dispatch uses the selected card's captured baseline. Clock restoration
# must succeed before restoring tighter stock timings; every write is read back.
RESTORE_BRANCH = r"""    nvparadise-hbm-stock)
        need_root nvparadise-hbm-stock
        mclk_revert || die "stock memory clock restoration failed"
        readback=$("$HBM_MCLK" get) || die "stock memory clock readback failed"
        readback_ndiv=$(printf '%s\n' "$readback" | sed -n 's/^NDIV \([0-9][0-9]*\) .*lock 1 .*/\1/p')
        [ "$readback_ndiv" = "$STOCK_NDIV" ] || die "stock memory clock readback failed"
        for kv in $STOCK_TIMINGS "REFRESH:$STOCK_REFRESH"; do
            field=${kv%:*}; value=${kv#*:}
            "$FBPA_REGS" set "$field" "$value" >/dev/null 2>&1 || die "stock timing $field restoration failed"
            [ "$("$FBPA_REGS" get "$field")" = "$value" ] || die "stock timing $field readback failed"
        done
        disarm
        say "NVPARADISE_HBM_STOCK_VERIFIED"
        ;;
"""


def _ok(result: dict) -> bool:
    return result["returncode"] == 0 and not any(
        result.get(k) for k in ("timed_out", "interrupted", "forced_kill")
    )


def _readback_ndiv(result: dict) -> int | None:
    # Upstream cur_ndiv falls back to its stock constant on failed reads. Never
    # use that fallback to prove that a setting or restoration succeeded.
    match = re.search(r"^NDIV ([0-9]+) .*\block 1\b", result["stdout"], re.M)
    return int(match[1]) if _ok(result) and match else None


def _executable(name: str) -> Path:
    path = shutil.which(
        name, path="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
    )
    if not path:
        raise HostError(
            f"170tune requires {name}; install its system package before prepare"
        )
    return tuning_runtime.trusted_executable(Path(path).resolve())


def _base_env(smi: Path | None = None) -> dict[str, str]:
    directories = [str(Path(p).resolve()) for p in ("/usr/bin", "/usr/sbin")]
    if smi:
        directories.insert(0, str(smi.parent))
    for directory in directories:
        trusted(Path(directory), True)
    return {
        "PATH": ":".join(dict.fromkeys(directories)),
        "HOME": "/root",
        "LANG": "C",
        "LC_ALL": "C",
    }


def _replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise HostError("pinned 170tune integration patch does not match source")
    return text.replace(old, new)


def _patch_scripts(source: Path, output: Path) -> None:
    script = (source / "170tune").read_text()
    # GNU timeout otherwise creates nested process groups that escape the
    # adapter's cancellation and can keep using the GPU during restoration.
    script = script.replace("timeout ", "timeout --foreground ")
    script = _replace_once(
        script,
        'resolve_gpu "${GPU:-0}"   # also loads the selected card\'s per-serial stock-override revert target',
        'resolve_gpu "${GPU:-0}"\n'
        '[ "$GPU_UUID" = "${NVPARADISE_EXPECTED_UUID:?selected UUID missing}" ] '
        '|| die "selected GPU identity changed"',
    )
    script = _replace_once(
        script, "    mclk-status) shift;", RESTORE_BRANCH + "    mclk-status) shift;"
    )
    atomic_write_text(output / "170tune", script, 0o755)
    oc = (source / "170hx-oc").read_text()
    oc = oc.replace("/usr/local/bin/nvml_oc", '"${NVML:?managed NVML helper missing}"')
    oc = _replace_once(
        oc,
        "nvidia-smi -pm 1 >/dev/null 2>&1",
        'nvidia-smi -i "${GPU:?selected GPU missing}" -pm 1 >/dev/null 2>&1 || { echo "persistence mode REFUSED"; exit 1; }',
    )
    oc = _replace_once(
        oc,
        'nvidia-smi -i "${GPU:?selected GPU missing}" -pm 1',
        '[ "$(nvidia-smi -i "${GPU:?selected GPU missing}" --query-gpu=uuid --format=csv,noheader)" = "${NVPARADISE_EXPECTED_UUID:?selected UUID missing}" ] || { echo "selected GPU identity changed"; exit 1; }\n'
        'nvidia-smi -i "$GPU" -pm 1',
    )
    oc = _replace_once(
        oc,
        'stock)    OFFSET=0   ; CLK=""     ; PL=250 ;;',
        'stock)    OFFSET=0   ; CLK=""     ; PL="${OC_STOCK_PL:?stock power limit missing}" ;;',
    )
    oc = _replace_once(
        oc,
        'nvidia-smi -i "$idx" -rgc >/dev/null 2>&1',
        'nvidia-smi -i "$idx" -rgc >/dev/null 2>&1 || echo "clock reset REFUSED"',
    )
    # Serial is an additional guard, not the selector: duplicate firmware serials
    # must never cause another physical card to inherit this operation.
    oc = _replace_once(
        oc,
        '  idx="${idx// /}"; devid=',
        '  idx="${idx// /}"; [ "$idx" = "${GPU:?selected GPU missing}" ] || continue; devid=',
    )
    atomic_write_text(output / "170hx-oc", oc, 0o755)


def _extract(payload: bytes, target: Path) -> None:
    if hashlib.sha256(payload).hexdigest() != ARCHIVE_SHA256:
        raise HostError("170tune source archive checksum mismatch")
    prefix = f"170tune-{COMMIT}/"
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
        for member in archive.getmembers():
            name = member.name
            if name == prefix.rstrip("/"):
                continue
            if not name.startswith(prefix) or not (member.isfile() or member.isdir()):
                raise HostError("unsafe member in pinned 170tune archive")
            relative = Path(name[len(prefix) :])
            if (
                relative.is_absolute()
                or ".." in relative.parts
                or member.size > 8 * 1024 * 1024
            ):
                raise HostError("unsafe path or size in pinned 170tune archive")
            path = target / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            if member.isdir():
                path.mkdir(exist_ok=True)
            else:
                stream = archive.extractfile(member)
                if stream is None:
                    raise HostError("incomplete 170tune source archive")
                path.write_bytes(stream.read())
                path.chmod(0o644)


def _installation(cache: Path) -> Path:
    return cache / f"{COMMIT}-{REVISION}"


def _verify_install(cache: Path) -> Path:
    installation = _installation(cache)
    manifest_path = installation / "manifest.json"
    trusted(manifest_path)
    try:
        manifest = json.loads(manifest_path.read_text())
        expected_names = {"170tune", *HELPERS.values()}
        if (
            manifest["commit"] != COMMIT
            or manifest["archive_sha256"] != ARCHIVE_SHA256
            or manifest["revision"] != REVISION
            or set(manifest["files"]) != expected_names
        ):
            raise ValueError("mismatched manifest")
        for name, expected in manifest["files"].items():
            path = tuning_runtime.trusted_executable(installation / "bin" / name)
            if sha256_file(path) != expected:
                raise ValueError(f"modified helper: {name}")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise HostError(
            f"170tune is not prepared or failed integrity checks: {error}; run tuning cmp170 prepare"
        ) from error
    return installation


def prepare(*, cache: Path = DEFAULT_CACHE) -> dict:
    """Build private pinned helpers. Never execute upstream's installer."""
    require_root()
    cache = Path(cache)
    trusted(cache, True)
    destination = _installation(cache)
    if destination.exists():
        _verify_install(cache)
        return {
            "status": "tuning-prepared",
            "tool": "170tune",
            "version": COMMIT,
            "source": COMMIT,
            "passed": True,
            "path": str(destination),
            "hardware_qualified": False,
        }
    gcc = _executable("gcc")
    nvcc_candidate = shutil.which("nvcc")
    candidates = [Path(nvcc_candidate)] if nvcc_candidate else []
    candidates.extend(
        Path(p) / "bin/nvcc" for p in ("/usr/local/cuda", "/opt/cuda", "/usr/lib/cuda")
    )
    nvcc = next(
        (
            tuning_runtime.trusted_executable(p.resolve())
            for p in candidates
            if p.is_file()
        ),
        None,
    )
    if nvcc is None:
        raise HostError(
            "170tune prepare requires the CUDA toolkit (nvcc and nvml.h); no packages or GPU settings were changed"
        )
    cuda = nvcc.parent.parent
    header = cuda / "include/nvml.h"
    trusted(header.resolve())
    if not header.is_file():
        raise HostError(
            f"170tune prepare requires the NVML development header: {header}"
        )
    mkdir(cache)
    staging = Path(tempfile.mkdtemp(prefix=".prepare-", dir=cache))
    try:
        with urllib.request.urlopen(ARCHIVE_URL, timeout=60) as response:
            payload = response.read(2 * 1024 * 1024 + 1)
        if len(payload) > 2 * 1024 * 1024:
            raise HostError("170tune archive exceeds expected size")
        source = staging / "source"
        source.mkdir()
        _extract(payload, source)
        output = staging / "bin"
        output.mkdir()
        build_env = _base_env()
        build_env["PATH"] = str(gcc.parent) + ":" + build_env["PATH"]
        builds = [
            ("hbm_mclk", gcc, ".c", []),
            ("fbpa_regs", gcc, ".c", []),
            ("nvml_oc", gcc, ".c", [f"-I{cuda / 'include'}", "-lnvidia-ml"]),
            ("gpu_selftest", nvcc, ".cu", ["-arch=sm_80"]),
            ("compute_check", nvcc, ".cu", ["-arch=sm_80", "-lcublas"]),
            ("ctx_probe", nvcc, ".cu", ["-arch=sm_80"]),
            ("oc_eff", nvcc, ".cu", ["-arch=sm_80", "-lcublas", "-lnvidia-ml"]),
        ]
        for name, compiler, suffix, flags in builds:
            result = tuning_runtime.run(
                [
                    str(compiler),
                    "-O2",
                    "-o",
                    str(output / name),
                    str(source / "tools" / (name + suffix)),
                    *flags,
                ],
                timeout=600,
                env=build_env,
            )
            if not _ok(result):
                raise HostError(
                    f"170tune build failed for {name}: {result['stderr'][-3000:]}"
                )
            tuning_runtime.trusted_executable(output / name)
        _patch_scripts(source / "tools", output)
        for name in ("170tune", "170hx-oc"):
            result = tuning_runtime.run(
                [str(_executable("bash")), "-n", str(output / name)], env=build_env
            )
            if not _ok(result):
                raise HostError(
                    f"170tune private script validation failed: {result['stderr']}"
                )
        manifest = {
            "commit": COMMIT,
            "archive_sha256": ARCHIVE_SHA256,
            "revision": REVISION,
            "files": {p.name: sha256_file(p) for p in output.iterdir()},
        }
        atomic_write_text(
            staging / "manifest.json", json.dumps(manifest, indent=2) + "\n"
        )
        os.rename(staging, destination)
    except OSError as error:
        raise HostError(f"cannot prepare 170tune: {error}") from error
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    _verify_install(cache)
    return {
        "status": "tuning-prepared",
        "tool": "170tune",
        "version": COMMIT,
        "source": COMMIT,
        "passed": True,
        "path": str(destination),
        "hardware_qualified": False,
    }


def _identity(gpu: str, smi: Path) -> dict:
    pci = normalize_bdf(gpu)
    result = tuning_runtime.run(
        [
            str(smi),
            "--query-gpu=index,uuid,pci.bus_id,pci.device_id,serial,power.default_limit",
            "--format=csv,noheader,nounits",
        ],
        timeout=20,
        env=_base_env(smi),
    )
    if not _ok(result):
        raise HostError("cannot resolve selected PCI device with nvidia-smi")
    matches = []
    for row in csv.reader(io.StringIO(result["stdout"])):
        if len(row) != 6:
            continue
        index, uuid, bdf, device, serial, power = (v.strip() for v in row)
        if re.fullmatch(
            r"0000[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]", bdf
        ):
            bdf = bdf[4:]
        if bdf.lower() != pci:
            continue
        device = device.lower().removeprefix("0x")
        if (
            device not in {"20c210de", "208210de"}
            or not index.isdigit()
            or not re.fullmatch(r"GPU-[A-Za-z0-9-]+", uuid)
            or not re.fullmatch(r"[A-Za-z0-9_-]+", serial)
            or serial in {"N/A", "Unknown", "unknown"}
        ):
            raise HostError(
                "170tune requires an identified CMP 170HX (20c2/2082) with a usable serial"
            )
        try:
            default_power = float(power)
        except ValueError as error:
            raise HostError("cannot read stock GPU power limit") from error
        if not 50 <= default_power <= 500:
            raise HostError("invalid stock GPU power limit")
        matches.append(
            {
                "pci": pci,
                "index": index,
                "uuid": uuid,
                "device": device[:4],
                "serial": serial,
                "default_power": power,
            }
        )
    if len(matches) != 1:
        raise HostError(f"expected one 170HX at {pci}; found {len(matches)}")
    return matches[0]


def _idle(identity: dict) -> None:
    # A shared /dev/nvidiactl or UVM client cannot be assigned safely to one card.
    # Preserve those workloads too; the persistence daemon itself is harmless.
    for client in gpu_client_processes():
        if str(client.get("command", "")).startswith("nvidia-persiste"):
            continue
        devices = set(client.get("devices", []))
        if devices & {
            f"/dev/nvidia{identity['index']}",
            "/dev/nvidiactl",
            "/dev/nvidia-uvm",
            "/dev/nvidia-uvm-tools",
        }:
            raise HostError(
                f"170tune needs an idle GPU; client PID {client['pid']} ({client['command']}) is active"
            )


def _require_manual_hbm(pci: str, modules: Path = Path("/sys/module")) -> None:
    """Do not race a loaded 3.x governor that owns this card's HBM settings."""
    for name in ("gpu_unlock",):
        module = modules / name
        if not module.exists():
            continue
        try:
            enabled = (module / "parameters/hbm_governor").read_text().strip().lower()
        except OSError:
            # Upstream gpu_unlock has no opt-out parameter. Unknown state must
            # not be mistaken for a disabled governor on an active module.
            enabled = "unknown"
        if enabled in {"0", "n", "no", "false", "off"}:
            continue
        try:
            targets = (module / "parameters/targets").read_text().strip().lower()
            selected = targets in {"", "all"} or pci in {
                normalize_bdf(value) for value in targets.split(",")
            }
        except (OSError, HostError):
            selected = True
        if selected:
            raise HostError(
                f"{name} may be governing HBM on {pci}; disable its governor before manual 170tune HBM operations"
            )


def _timings(value: str | None) -> str:
    tokens = (value or "").split()
    if len(tokens) % 2:
        raise HostError("timings require FIELD VALUE pairs")
    pairs = {}
    for field, number in zip(tokens[::2], tokens[1::2]):
        field = field.upper()
        if (
            field not in FIELDS
            or field in pairs
            or not number.isdigit()
            or not 1 <= int(number) <= 65535
        ):
            raise HostError("unsupported, duplicate or invalid HBM timing")
        pairs[field] = int(number)
    return " ".join(f"{field} {pairs[field]}" for field in sorted(pairs))


def _integer(value: int | None, name: str, low: int, high: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not low <= value <= high
    ):
        raise HostError(f"{name} must be an integer between {low} and {high}")
    return value


def _stock_file(state: Path, identity: dict, *, required: bool) -> Path:
    path = state / "stock" / (identity["serial"] + ".conf")
    trusted(path)
    if not path.exists():
        if required:
            raise HostError(
                "capture this card's factory-stock baseline with snapshot-stock before HBM tuning"
            )
        return path
    values = {}
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        match = re.fullmatch(
            r'(STOCK_NDIV|STOCK_REFRESH)=([0-9]+)|STOCK_TIMINGS="([A-Z0-9_: ]+)"', line
        )
        if not match:
            raise HostError("invalid managed 170tune stock snapshot")
        key = match[1] or "STOCK_TIMINGS"
        if key in values:
            raise HostError("duplicate field in managed 170tune stock snapshot")
        values[key] = match[2] if match[1] else match[3]
    if set(values) != {"STOCK_NDIV", "STOCK_REFRESH", "STOCK_TIMINGS"} or int(
        values["STOCK_NDIV"]
    ) not in ({54, 64} if identity["device"] == "20c2" else {45}):
        raise HostError("managed stock snapshot does not match this 170HX SKU")
    if not all(
        re.fullmatch(r"0|[1-9][0-9]*", values[key])
        for key in ("STOCK_NDIV", "STOCK_REFRESH")
    ) or not re.fullmatch(
        r"[A-Z][A-Z0-9_]*:(?:0|[1-9][0-9]*)(?: [A-Z][A-Z0-9_]*:(?:0|[1-9][0-9]*))*",
        values["STOCK_TIMINGS"],
    ):
        raise HostError("stock snapshot requires exact FIELD:VALUE timing tokens")
    normalized = _timings(
        values["STOCK_TIMINGS"].replace(":", " ")
        + " REFRESH "
        + values["STOCK_REFRESH"]
    )
    if set(normalized.split()[::2]) != FIELDS:
        raise HostError("stock snapshot must include every supported timing field")
    return path


def execute(
    action: str,
    *,
    gpu: str,
    offset: int | None = None,
    clock: int | None = None,
    power: int | None = None,
    ndiv: int | None = None,
    timings: str | None = None,
    sweeps: int = 4,
    timeout: float = 1800,
    cache: Path = DEFAULT_CACHE,
) -> dict:
    """Run only explicit selected-card actions, with failure rollback attempts."""
    require_root()
    if action not in ACTIONS:
        raise HostError("unsupported 170tune action")
    if not isinstance(timeout, (int, float)) or not 1 <= timeout <= 86400:
        raise HostError("170tune timeout must be between 1 and 86400 seconds")
    arguments = [action]
    if action == "apply":
        offset = _integer(offset, "offset", 0, 350)
        clock = _integer(clock, "clock", 210, 1650)
        power = _integer(power, "power", 100, 300)
        arguments = ["apply", "custom", str(offset), str(clock)]
    if action in {"hbm-gate", "mclk-gate"}:
        ndiv = _integer(ndiv, "ndiv", 30, 80)
        sweeps = _integer(sweeps, "sweeps", 1, 100)
        normalized = _timings(timings)
        if action == "mclk-gate" and normalized:
            raise HostError("use hbm-gate for custom timing values")
        arguments = ["hbm-gate", "--ndiv", str(ndiv), "--sweeps", str(sweeps)]
        if normalized:
            arguments += ["--timings", normalized]
    if action == "hbm-stock":
        arguments = ["nvparadise-hbm-stock"]
    cache = Path(cache)
    installation = _verify_install(cache)
    smi = _executable("nvidia-smi")
    identity = _identity(gpu, smi)
    if action in {"snapshot-stock", "hbm-gate", "mclk-gate", "hbm-stock"}:
        _require_manual_hbm(identity["pci"])
    if action not in {"preflight", "mclk-status"}:
        _idle(identity)
    # Firmware serials are not necessarily unique across cards. Keep upstream's
    # serial-named snapshots and receipts inside a physical-GPU UUID directory.
    state = cache / "state" / identity["uuid"]
    mkdir(state)
    for entry in state.rglob("*"):
        trusted(entry, entry.is_dir())
    # Upstream sources this snapshot. Validate its root trust and literal format
    # even for read-only commands, before allowing the shell to read it.
    stock = _stock_file(
        state, identity, required=action in {"hbm-gate", "mclk-gate", "hbm-stock"}
    )
    if action == "snapshot-stock" and stock.exists():
        raise HostError(
            "a stock snapshot already exists for this card; preserve the original baseline"
        )
    env = _base_env(smi)
    env.update({key: str(installation / "bin" / name) for key, name in HELPERS.items()})
    env.update(
        STATE=str(state),
        GPU=identity["index"],
        GPU_BDF=identity["pci"],
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES=identity["uuid"],
        NVPARADISE_EXPECTED_UUID=identity["uuid"],
        OC_STOCK_PL=identity["default_power"],
        SWEEP_FRAC="0.95",
    )
    # Do not let optional helper discovery execute binaries in an unrelated install.
    for key in ("BENCH", "TRIAD", "NVBENCH", "MEMPROBE"):
        env[key] = str(installation / "bin" / "unavailable")
    if power is not None:
        env["OC_PL"] = str(power)
    if _identity(gpu, smi) != identity:
        raise HostError("GPU identity or index changed before 170tune operation")
    command = [str(installation / "bin/170tune"), "-i", identity["index"]]
    if action == "snapshot-stock":
        probe = tuning_runtime.run(command + ["mclk-status"], timeout=30, env=env)
        if _readback_ndiv(probe) not in (
            {54, 64} if identity["device"] == "20c2" else {45}
        ):
            raise HostError(
                "snapshot-stock requires the selected card at a known factory stock memory clock"
            )
    result = tuning_runtime.run(command + arguments, timeout=timeout, env=env)
    output = result["stdout"] + result["stderr"]
    passed = _ok(result)
    if action in {"apply", "reset"}:
        passed = (
            passed
            and " REFUSED" not in output
            and f"GPU {identity['index']} ({identity['serial']}) profile=" in output
        )
    if action in {"hbm-gate", "mclk-gate"}:
        passed = passed and "HBM PROFILE QUALIFIED:" in output
        if passed:
            readback = tuning_runtime.run(
                command + ["mclk-status"], timeout=30, env=env
            )
            passed = _readback_ndiv(readback) == ndiv
            output += (
                "\nFinal memory clock readback:\n"
                + readback["stdout"]
                + readback["stderr"]
            )
            for key in ("timed_out", "interrupted", "forced_kill"):
                result[key] = result[key] or readback[key]
    if action == "hbm-stock":
        passed = passed and "NVPARADISE_HBM_STOCK_VERIFIED" in output
    if action == "snapshot-stock":
        if passed:
            try:
                _stock_file(state, identity, required=True)
            except HostError as error:
                passed = False
                output += f"\nInvalid stock capture: {error}\n"
        if not passed:
            # This action refuses preexisting snapshots before running. Remove
            # only its new incomplete capture so a failed attempt is retryable.
            trusted(stock)
            if stock.exists():
                stock.unlink()
            output += "\nFailed stock capture discarded; the original baseline was not replaced.\n"
    recovery = None
    # Upstream has no signal traps. A timeout never proves restoration. Re-check
    # identity before explicitly attempting selected-card restoration afterwards.
    if not passed and action in {"apply", "hbm-gate", "mclk-gate"}:
        try:
            if _identity(gpu, smi) != identity:
                raise HostError("GPU identity changed; rollback not attempted")
            restore = "reset" if action == "apply" else "nvparadise-hbm-stock"
            rollback = tuning_runtime.run(command + [restore], timeout=120, env=env)
            recovery_output = rollback["stdout"] + rollback["stderr"]
            restored = _ok(rollback) and " REFUSED" not in recovery_output
            if restore == "reset":
                restored = (
                    restored
                    and f"GPU {identity['index']} ({identity['serial']}) profile=stock"
                    in recovery_output
                )
            else:
                restored = (
                    restored and "NVPARADISE_HBM_STOCK_VERIFIED" in recovery_output
                )
            recovery = {
                "attempted": True,
                "passed": restored,
                "target": "factory-stock",
                "output": recovery_output,
                **{
                    k: rollback[k]
                    for k in ("returncode", "timed_out", "interrupted", "forced_kill")
                },
            }
        except HostError as error:
            recovery = {"attempted": False, "passed": False, "error": str(error)}
    return {
        "status": "tuning-result",
        "tool": "170tune",
        "version": COMMIT,
        "source": COMMIT,
        "action": action,
        "pci": identity["pci"],
        "gpu_uuid": identity["uuid"],
        "passed": passed,
        "state": "completed" if passed else "failed",
        "output": output,
        "recovery": recovery,
        "hardware_qualified": False,
        "qualification": "Hardware/workload qualification remains pending; settings are temporary and no boot service was enabled.",
        **{
            k: result[k]
            for k in ("returncode", "timed_out", "interrupted", "forced_kill")
        },
    }
