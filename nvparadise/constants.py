from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DEFAULT_INSTALL_ROOT = Path("/opt/nvparadise")
DEFAULT_STATE_PATH = Path("/var/lib/nvparadise/state.json")
DEFAULT_CONFIG_PATH = Path("/etc/modprobe.d/zz-nvparadise.conf")
DEFAULT_SERVICE_PATH = Path("/etc/systemd/system/nvparadise.service")
DEFAULT_SYSCTL_PATH = Path("/etc/sysctl.d/99-nvparadise-hugepages.conf")
DEFAULT_RESULTS_ROOT = Path("/var/lib/nvparadise/results")

REBOOT_REQUIRED = 10
SUPPORTED_DEVICE = "2082"
SUPPORTED_VENDOR = "10de"

# Exact cold, DSOV-clear source topology used by the audited package recipes.
# The GPC-defective value is a tie-break reference for a nonzero cold shadow;
# the other fields form the stable structural fingerprint. These values select
# a known recipe and are not merely a generic CMP 170HX model signature.
PACKAGE_REFERENCE_GPC_DEFECTIVE = 0x80
PACKAGE_REFERENCE_GPC_DISABLE = 0x85
PACKAGE_REFERENCE_PACKED_PES_DISABLE = 0x00E001C7
PACKAGE_REFERENCE_TPC_OPT = (0xFF, 0x01, 0xFF, 0x01, 0x00, 0x00, 0x01, 0xFF)
PACKAGE_REFERENCE_TPC_RECONFIG = (0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x00, 0x00)

# A card is eligible only when the GPC-disable, packed PES, TPC-source, and
# TPC-RECONFIG structures form a complete isomorphism of the audited package
# source. A single cold GPC-defective bit pins the corresponding package GPC;
# zero is an admitted pre-driver shadow and leaves that class symmetric. GPCs
# still indistinguishable are paired in ascending physical order, and the
# number of equivalent mappings is retained in the audit metadata.

CORE_BUNDLE_SHA256 = "8984976397f7fb9c5c7c07d6c22f62101df5056966f25a6e3af8f1bf59d7f4e9"
HELPER_BUNDLE_SHA256 = (
    "0c68d5f1d26ef2bc0b95ed7844e2f72d5ae36dad4401b342d558809acc4ec334"
)
CORE_BUNDLE_SIZE = 32_328
HELPER_BUNDLE_SIZE = 51_790


@dataclass(frozen=True)
class RuntimeAsset:
    key: str
    destination: str
    sha256: str
    mode: int
    size: int
    install: bool = True


CORE_ASSETS = (
    RuntimeAsset(
        "topology-template",
        "",
        "782c5002c8ba5c3ef9af44721005fc22349b6afbbd324fc15b612ddde0cd4373",
        0o644,
        13_883,
        False,
    ),
    RuntimeAsset(
        "sm78-plan",
        "tools/nvparadise_sm78_plan.py",
        "17d9111c148c82ff131bb1ab6a3903f30797cbf946e1c7461c27e70864a1cc70",
        0o644,
        17_492,
    ),
    RuntimeAsset(
        "sm106-plan",
        "tools/nvparadise_sm106_plan.py",
        "45d61c8d2e845d99fbcdf3d030569f123b9052b864d4ac48e4b4d1a3970582b0",
        0o644,
        17_643,
    ),
    RuntimeAsset(
        "sm112-plan",
        "tools/nvparadise_sm112_plan.py",
        "be98a8f580cffb0b0723004a64d090f09f1184b5f1281ce6ed9bb9340d75b3dd",
        0o644,
        17_636,
    ),
    RuntimeAsset(
        "sm114-plan",
        "tools/nvparadise_sm114_plan.py",
        "b4174199ae9072560608295f4db7cf7946c5b9cc80183f5a0cf17763ef956059",
        0o644,
        17_723,
    ),
    RuntimeAsset(
        "sm116-plan",
        "tools/nvparadise_sm116_plan.py",
        "1c9459d616684e94527e11f16cc1ba70dbfd41b6df59092f49cdd2e5e308862f",
        0o644,
        17_671,
    ),
    RuntimeAsset(
        "sm118-plan",
        "tools/nvparadise_sm118_plan.py",
        "86bc0e8f03dc7170905f08abf32cdf909f1231b7ab9e874a8dd9032dd684b708",
        0o644,
        17_671,
    ),
    RuntimeAsset(
        "sm120-plan",
        "tools/nvparadise_sm120_plan.py",
        "07b7ae1383c89533ae1e6b3575427f76bfba715ffb615714a73ccfa87702e57f",
        0o644,
        17_671,
    ),
    RuntimeAsset(
        "sm122-plan",
        "tools/nvparadise_sm122_plan.py",
        "d17d5e4bc52a4bf2d46691a2ff4359e6d6bd9276845a1d6d5d702b3e7e581aac",
        0o644,
        17_671,
    ),
    RuntimeAsset(
        "sm124-plan",
        "tools/nvparadise_sm124_plan.py",
        "9ef424c7e3d4578177905a48f6946c9a60710eef5c739002cdfe3045cb4dbca6",
        0o644,
        17_778,
    ),
    RuntimeAsset(
        "sm126-plan",
        "tools/nvparadise_sm126_plan.py",
        "7d0a709882d31cc57db273a435164775fec715b736fe548950e5c619837167a4",
        0o644,
        17_671,
    ),
    RuntimeAsset(
        "sm-probe",
        "tools/nvparadise_sm_probe.py",
        "a7b017f5930467de318bd25c0aa055bf9b63c435280cf13954e4169e913342a4",
        0o755,
        17_330,
    ),
    RuntimeAsset(
        "fma-benchmark",
        "tools/nvparadise_fma_benchmark.py",
        "18c7165007c3744700dbc16c74ec384bbea974ff1b3ffd1b5ac66347ed2e034c",
        0o755,
        15_178,
    ),
    RuntimeAsset(
        "tensor-benchmark",
        "tools/nvparadise_tensor_benchmark.py",
        "fc6aaa9881c8de935119921d0175211a5cea9bf5f6edb2af5ef2395e254d4d06",
        0o755,
        17_011,
    ),
)

HELPER_ASSETS = (
    RuntimeAsset(
        "refire-helper",
        "runtime/nvparadise_helper/nvparadise_refire.py",
        "e602105b97452a43c0d4b2207b0bafd43a8745ae5bec85402c58478e514f0a19",
        0o644,
        38_061,
    ),
    RuntimeAsset(
        "booter-image",
        "runtime/nvparadise_helper/nvparadise_booter_image.bin",
        "653506089df3a587df33ac2aa1eb336d40a0ea2e4852d80611754ab56cbfba68",
        0o644,
        60_160,
    ),
    RuntimeAsset(
        "booter-signature",
        "runtime/nvparadise_helper/nvparadise_booter_signature.bin",
        "52b5cb1af90737f9e41dbcd4f3d50f19b579e87b3b4e71fadecf54bbc2cf3929",
        0o644,
        384,
    ),
)

# NVParadise-owned runtime tools. Unlike the research-derived assets above,
# these are shipped directly from this source tree and are included in the
# same hashed runtime manifest.
LOCAL_RUNTIME_ASSETS = (
    ("assets/nvparadise_memory_mix.py", "tools/nvparadise_memory_mix.py", 0o755),
)


@dataclass(frozen=True)
class Target:
    sm_count: int
    applier: str
    label: str


AUDITED_PLAN_TARGETS = (78, 106, 112, 114, 116, 118, 120, 122, 124, 126)
AUTO_TUNE_START = 126
AUTO_TUNE_MAX = 126

# Only targets backed by an extracted, hash-validated package plan are valid.
# NVParadise must never invent an intermediate register stream from an SM
# count: a numerically plausible topology can pass register readback and still
# fail GSP/CUDA initialization.
TARGETS = {
    sm_count: Target(
        sm_count,
        f"tools/nvparadise_sm{sm_count}_boot.py",
        (
            "package recipe; known workload-stability risk"
            if sm_count == 126
            else "package transition recipe; not independently qualified"
            if sm_count == 118
            else "audited package recipe"
        ),
    )
    for sm_count in AUDITED_PLAN_TARGETS
}

# Automatic tuning starts at the highest package-backed recipe and descends,
# stopping at the first candidate that passes the full workload on every GPU.
# SM118 is included because the package contains an exact stream for it; the
# runtime workload must still qualify it on the current die. SM78 is the final
# conservative package-backed recovery candidate.
AUTO_TUNE_TARGETS = (126, 124, 122, 120, 118, 116, 114, 112, 106, 78)
AUTO_TUNE_FALLBACK_TARGETS = (78,)

# Runtime TPC-disable masks from the audited plans. Each enabled TPC contains
# two SMs. These masks drive visualization only; the hashed plan is always the
# source of truth used by the boot applier.
TARGET_TPC_MASKS = {
    78: (0xFE, 0x01, 0xFF, 0x00, 0x00, 0x00, 0x01, 0xFF),
    106: (0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x01, 0xFF),
    112: (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF),
    114: (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFE),
    116: (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xF6),
    118: (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xB6),
    120: (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xA6),
    122: (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xA2),
    124: (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x22),
    126: (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02),
}

REGISTRY_DWORDS = (
    "RmForceEnableGen2=1;"
    "RMPcieLinkSpeed=0x1;"
    "RM1457588=1;"
    "RM1774520=1;"
    "CmpUnlockerSmReconfig=1;"
)
