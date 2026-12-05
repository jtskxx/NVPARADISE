#!/usr/bin/env python3
"""Pure plan for the package-style SM124 GPC7 TPC7 target with TPC5 disabled.

This module fixes the exact 20-word IFF stream, the accepted driverless
post-FLR topology, and the CUDA122 runtime proof. It performs no host or
hardware access.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from collections.abc import Mapping


START_ROW = 488
END_ROW = 507
DIRECT_WRITE_OPCODE = 0x3D
LIVE_EXECUTION_ENABLED = True

EN_SW_OVERRIDE = 0x00820040
OPT_GPC_DISABLE = 0x00820350
PACKED_PES_DISABLE = 0x00820690
OPT_TPC_DISABLE_BASE = 0x00820760

ENTRY_GPC_DISABLE = 0x00
TARGET_GPC_DISABLE = 0x00
GPC_DEFECTIVE = 0x80
ENTRY_PACKED_PES_DISABLE = 0x00000000
TARGET_PACKED_PES_DISABLE = 0x00000000
ENTRY_TPC_OPT = (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xA2)
TARGET_TPC_OPT = (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x22)

ENTRY_TPC_RECONFIG = (0, 0, 0, 0, 1, 1, 0, 0)
ZERO_TPC_BANK = (0,) * 8
ENTRY_TPC_STATUS = (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xA2)
TARGET_DRIVERLESS_TPC_STATUS = (
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x22,
)
TARGET_RUNTIME_TPC_STATUS = (
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x22,
)
TARGET_DRIVERLESS_TPC_OVERRIDE = (0, 0, 0, 0, 1, 1, 0, 0)
ENTRY_PES_STATUS = (0, 0, 0, 0, 0, 0, 0, 0)
TARGET_PES_STATUS = (0, 0, 0, 0, 0, 0, 0, 0)

EXPECTED_BOOT = 0x170000A1
EXPECTED_IFF_RECORD = 0x01FB01E8
EXPECTED_FUSECTRL_IDLE = 0xE0040000
EXPECTED_MAX_GPCS = 8
EXPECTED_MAX_TPCS = 8
ENTRY_RING_GPCS = 8
TARGET_RING_GPCS = 8

EXPECTED_DRIVERLESS_TPCS = 62
EXPECTED_DRIVERLESS_SMS = 124
EXPECTED_RUNTIME_TPCS = 62
EXPECTED_RUNTIME_SMS = 124
MINIMUM_RUNTIME_ROUNDS = 32

EXPECTED_DEVICE_CONTROL_PREVALUE = 0x2930
EXPECTED_DEVICE_CONTROL_WRITE = 0xA930
DEVICE_CONTROL_FLR_BIT = 0x8000
MINIMUM_POST_FLR_QUIET_NS = 100_000_000


class PlanError(ValueError):
    """The SM124 plan does not satisfy its fixed contract."""


def _u32(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PlanError(f"{label} is not an integer")
    if not 0 <= value <= 0xFFFFFFFF:
        raise PlanError(f"{label} is not a u32")
    return value


def encode_direct_header(address: int) -> int:
    address = _u32(address, "IFF direct-write address")
    if address & 3:
        raise PlanError("IFF direct-write address is not dword aligned")
    header = ((address >> 2) << 6) | DIRECT_WRITE_OPCODE
    if header > 0xFFFFFFFF:
        raise PlanError("IFF direct-write header exceeds u32")
    return header


def decode_direct_header(word: int) -> tuple[int, int]:
    word = _u32(word, "IFF header")
    return word & 0x3F, (word & ~0x3F) >> 4


TRIAL_RECORDS = (
    (EN_SW_OVERRIDE, 0x00000001),
    (OPT_GPC_DISABLE, TARGET_GPC_DISABLE),
    (PACKED_PES_DISABLE, TARGET_PACKED_PES_DISABLE),
    (OPT_TPC_DISABLE_BASE + 0x00, TARGET_TPC_OPT[0]),
    (OPT_TPC_DISABLE_BASE + 0x04, TARGET_TPC_OPT[1]),
    (OPT_TPC_DISABLE_BASE + 0x08, TARGET_TPC_OPT[2]),
    (OPT_TPC_DISABLE_BASE + 0x0C, TARGET_TPC_OPT[3]),
    (OPT_TPC_DISABLE_BASE + 0x18, TARGET_TPC_OPT[6]),
    (OPT_TPC_DISABLE_BASE + 0x1C, TARGET_TPC_OPT[7]),
    (EN_SW_OVERRIDE, 0x00000001),
)


def build_trial_words() -> tuple[int, ...]:
    words: list[int] = []
    for address, value in TRIAL_RECORDS:
        words.extend((encode_direct_header(address), _u32(value, "IFF payload")))
    return tuple(words)


def stream_sha256(words: tuple[int, ...] | None = None) -> str:
    if words is None:
        words = build_trial_words()
    if not isinstance(words, tuple) or len(words) != 20:
        raise PlanError("stream hash requires exactly twenty words")
    payload = b"".join(struct.pack("<I", _u32(word, "stream word")) for word in words)
    return hashlib.sha256(payload).hexdigest()


def _active_tpcs(status_masks: tuple[int, ...]) -> int:
    if len(status_masks) != 8:
        raise PlanError("TPC status vector must contain eight masks")
    return sum(8 - _u32(mask, "TPC status mask").bit_count()
               for mask in status_masks)


def validate_stream() -> dict:
    words = build_trial_words()
    if len(TRIAL_RECORDS) != 10 or len(words) != 20:
        raise PlanError("SM124 stream must contain ten complete records")
    parsed = []
    for index, (address, payload) in enumerate(TRIAL_RECORDS):
        header = encode_direct_header(address)
        if words[2 * index] != header or words[2 * index + 1] != payload:
            raise PlanError(f"record {index} does not round-trip")
        opcode, decoded_address = decode_direct_header(header)
        if opcode != DIRECT_WRITE_OPCODE or decoded_address != address:
            raise PlanError(f"record {index} does not decode")
        parsed.append({
            "rows": [START_ROW + 2 * index, START_ROW + 2 * index + 1],
            "address": address,
            "header": header,
            "payload": payload,
            "opcode": opcode,
        })

    if (ENTRY_GPC_DISABLE ^ TARGET_GPC_DISABLE) != 0x00:
        raise PlanError("GPC source delta is not the exact 122-to-124 transition")
    if (ENTRY_PACKED_PES_DISABLE ^ TARGET_PACKED_PES_DISABLE) != 0x00:
        raise PlanError("PES source delta is not the exact 122-to-124 transition")
    if tuple(a ^ b for a, b in zip(ENTRY_TPC_OPT, TARGET_TPC_OPT)) != (
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80):
        raise PlanError("TPC source delta is not exactly GPC7/TPC7")
    if _active_tpcs(TARGET_RUNTIME_TPC_STATUS) != EXPECTED_RUNTIME_TPCS:
        raise PlanError("runtime TPC count is not 62")
    if EXPECTED_RUNTIME_TPCS * 2 != EXPECTED_RUNTIME_SMS:
        raise PlanError("runtime SM count is not twice the TPC count")
    if _active_tpcs(TARGET_DRIVERLESS_TPC_STATUS) != EXPECTED_DRIVERLESS_TPCS:
        raise PlanError("driverless TPC count is not 62")

    return {
        "schema": "cmp120-sm124-gpc7-tpc7-tp5-disabled.stream.v1",
        "start_row": START_ROW,
        "end_row": END_ROW,
        "record_count": len(TRIAL_RECORDS),
        "trial_words": list(words),
        "stream_le_u32_sha256": stream_sha256(words),
        "records": parsed,
        "gpc7_tpc_source": OPT_TPC_DISABLE_BASE + 0x1C,
        "source_delta": {
            "gpc_disable": [ENTRY_GPC_DISABLE, TARGET_GPC_DISABLE],
            "packed_pes_disable": [
                ENTRY_PACKED_PES_DISABLE, TARGET_PACKED_PES_DISABLE],
            "tpc_opt": [list(ENTRY_TPC_OPT), list(TARGET_TPC_OPT)],
        },
    }


DRIVERLESS_OBSERVER_KEYS = frozenset({
    "boot", "max_gpcs", "max_tpcs", "fusectrl", "fuseaddr",
    "fusewdata", "iff_record", "en", "iff", "dsov", "gpc_disable",
    "gpc_defective", "gpc_status", "gpc_ctrl", "packed_pes_disable",
    "ring_gpcs",
    *(f"tpc_opt_{gpc}" for gpc in range(8)),
    *(f"tpc_ctrl_{gpc}" for gpc in range(8)),
    *(f"tpc_override_{gpc}" for gpc in range(8)),
    *(f"tpc_reconfig_{gpc}" for gpc in range(8)),
    *(f"tpc_status_{gpc}" for gpc in range(8)),
    *(f"pes_status_{gpc}" for gpc in range(8)),
})


def _observer_vector(snapshot: Mapping[str, object], prefix: str) -> tuple[int, ...]:
    return tuple(_u32(snapshot[f"{prefix}_{gpc}"], f"{prefix}_{gpc}")
                 for gpc in range(8))


def classify_driverless_snapshot(snapshot: Mapping[str, object]) -> dict:
    """Classify the complete driverless topology sample after FLR."""
    if not isinstance(snapshot, Mapping) or set(snapshot) != DRIVERLESS_OBSERVER_KEYS:
        observed = sorted(snapshot) if isinstance(snapshot, Mapping) else None
        raise PlanError(
            f"driverless observer keys differ: observed={observed}, "
            f"expected={sorted(DRIVERLESS_OBSERVER_KEYS)}")
    exact = {key: _u32(value, key) for key, value in snapshot.items()}
    errors: list[str] = []
    expected_common = {
        "boot": EXPECTED_BOOT,
        "max_gpcs": EXPECTED_MAX_GPCS,
        "max_tpcs": EXPECTED_MAX_TPCS,
        "fusectrl": EXPECTED_FUSECTRL_IDLE,
        "fusewdata": 0,
        "iff_record": EXPECTED_IFF_RECORD,
        "dsov": 0,
        "gpc_defective": GPC_DEFECTIVE,
        "gpc_ctrl": 0,
    }
    for key, expected in expected_common.items():
        if exact[key] != expected:
            errors.append(f"{key}={exact[key]:#x}, expected {expected:#x}")
    if exact["en"] not in (0, 1) or exact["iff"] not in (0, 1):
        errors.append("EN/IFF is outside the binary domain")
    if not 0 <= exact["fuseaddr"] <= 511:
        errors.append("FUSEADDR is outside the 512-row space")
    if _observer_vector(exact, "tpc_ctrl") != ZERO_TPC_BANK:
        errors.append("TPC CTRL changed")
    if _observer_vector(exact, "tpc_override") != TARGET_DRIVERLESS_TPC_OVERRIDE:
        errors.append("TPC override is not the expected 112-SM driverless vector")
    if _observer_vector(exact, "tpc_reconfig") != ENTRY_TPC_RECONFIG:
        errors.append("TPC RECONFIG changed before the SM120 runtime driver")

    source = (
        exact["gpc_disable"], exact["packed_pes_disable"],
        _observer_vector(exact, "tpc_opt"),
    )
    status = (
        exact["gpc_status"], _observer_vector(exact, "tpc_status"),
        _observer_vector(exact, "pes_status"), exact["ring_gpcs"],
    )
    target_source = (
        TARGET_GPC_DISABLE, TARGET_PACKED_PES_DISABLE, TARGET_TPC_OPT,
    )
    target_status = (
        TARGET_GPC_DISABLE, TARGET_DRIVERLESS_TPC_STATUS,
        TARGET_PES_STATUS, TARGET_RING_GPCS,
    )

    if errors:
        outcome = "invalid-observer-invariant"
        valid = False
        source_transition_observed = False
        runtime_permitted = False
    elif source == target_source and status == target_status:
        outcome = "exact-sm124-gpc7-tpc7-tp5-disabled-target-transition"
        valid = True
        source_transition_observed = True
        runtime_permitted = True
    elif source == target_source:
        outcome = "source-transition-without-exact-admission"
        valid = False
        source_transition_observed = True
        runtime_permitted = False
        errors.append("target sources landed without exact STATUS/PES/ring admission")
    else:
        outcome = "invalid-partial-or-unplanned-topology"
        valid = False
        source_transition_observed = False
        runtime_permitted = False
        errors.append("post-FLR source/status tuple is not the exact SM120 target")

    return {
        "schema": "cmpunlocker.pkg120-sm124-gpc7-tpc7-tp5-disabled.driverless-classification.v1",
        "valid": valid,
        "outcome": outcome,
        "source_transition_observed": source_transition_observed,
        "runtime_permitted": runtime_permitted,
        "expected_driverless_tpcs": EXPECTED_DRIVERLESS_TPCS,
        "expected_driverless_sms": EXPECTED_DRIVERLESS_SMS,
        "errors": errors,
    }


RUNTIME_PROOF_KEYS = frozenset({
    "reported_sms", "observed_sms", "observed_sm_ids", "active_gpcs",
    "active_tpcs", "rounds", "checked_threads", "arithmetic_errors",
    "xids", "fallen_off_bus",
})


def classify_runtime_proof(proof: Mapping[str, object]) -> dict:
    """Classify the complete CUDA runtime proof after mode-1 driver load."""
    if not isinstance(proof, Mapping) or set(proof) != RUNTIME_PROOF_KEYS:
        observed = sorted(proof) if isinstance(proof, Mapping) else None
        raise PlanError(
            f"runtime proof keys differ: observed={observed}, "
            f"expected={sorted(RUNTIME_PROOF_KEYS)}")
    exact_ints = {
        key: value for key, value in proof.items()
        if key not in ("observed_sm_ids", "xids", "fallen_off_bus")
    }
    errors: list[str] = []
    for key, value in exact_ints.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            errors.append(f"{key} is not a nonnegative exact integer")
    if not errors:
        expected = {
            "reported_sms": EXPECTED_RUNTIME_SMS,
            "observed_sms": EXPECTED_RUNTIME_SMS,
            "active_gpcs": 8,
            "active_tpcs": EXPECTED_RUNTIME_TPCS,
            "arithmetic_errors": 0,
        }
        for key, value in expected.items():
            if exact_ints[key] != value:
                errors.append(f"{key}={exact_ints[key]}, expected {value}")
        if exact_ints["rounds"] < MINIMUM_RUNTIME_ROUNDS:
            errors.append(
                f"rounds={exact_ints['rounds']}, expected at least "
                f"{MINIMUM_RUNTIME_ROUNDS}")
        expected_threads = (
            exact_ints["reported_sms"] * 1024 * exact_ints["rounds"])
        if exact_ints["checked_threads"] != expected_threads:
            errors.append(
                f"checked_threads={exact_ints['checked_threads']}, expected "
                f"{expected_threads}")
    smids = proof["observed_sm_ids"]
    if (not isinstance(smids, list) or
            any(isinstance(item, bool) or not isinstance(item, int)
                for item in smids) or smids != list(range(EXPECTED_RUNTIME_SMS))):
        errors.append("observed SM IDs are not exactly 0..123")
    if proof["xids"] != []:
        errors.append("runtime proof contains an Xid")
    if proof["fallen_off_bus"] is not False:
        errors.append("runtime proof does not exclude a fallen-off-bus event")
    accepted = not errors
    return {
        "schema": "cmpunlocker.pkg120-sm124-gpc7-tpc7-tp5-disabled.runtime-classification.v1",
        "accepted": accepted,
        "outcome": "sm124-gpc7-tpc7-tp5-disabled-accepted" if accepted else "runtime-rejected",
        "errors": errors,
    }


def plan() -> dict:
    stream = validate_stream()
    return {
        "schema": "cmpunlocker.pkg120-sm124-gpc7-tpc7-tp5-disabled.plan.v1",
        "name": "coherent-gpc7-tpc7-tp5-disabled-package-iff-direct-flr-sm124-health-trial",
        "live_execution_enabled": True,
        "stream": stream,
        "entry": {
            "gpc_disable": ENTRY_GPC_DISABLE,
            "gpc_defective": GPC_DEFECTIVE,
            "packed_pes_disable": ENTRY_PACKED_PES_DISABLE,
            "tpc_opt": list(ENTRY_TPC_OPT),
            "tpc_reconfig": list(ENTRY_TPC_RECONFIG),
            "tpc_status": list(ENTRY_TPC_STATUS),
            "pes_status": list(ENTRY_PES_STATUS),
            "ring_gpcs": ENTRY_RING_GPCS,
            "driverless_tpcs": 61,
            "stable_runtime_sms": 122,
        },
        "target": {
            "gpc_disable": TARGET_GPC_DISABLE,
            "gpc_defective": GPC_DEFECTIVE,
            "packed_pes_disable": TARGET_PACKED_PES_DISABLE,
            "tpc_opt": list(TARGET_TPC_OPT),
            "driverless_tpc_status": list(TARGET_DRIVERLESS_TPC_STATUS),
            "driverless_tpc_override": list(TARGET_DRIVERLESS_TPC_OVERRIDE),
            "driverless_pes_status": list(TARGET_PES_STATUS),
            "driverless_ring_gpcs": TARGET_RING_GPCS,
            "driverless_tpcs": EXPECTED_DRIVERLESS_TPCS,
            "driverless_sms": EXPECTED_DRIVERLESS_SMS,
            "runtime_tpc_status_after_mode1_reconfig":
                list(TARGET_RUNTIME_TPC_STATUS),
            "runtime_tpcs": EXPECTED_RUNTIME_TPCS,
            "runtime_sms": EXPECTED_RUNTIME_SMS,
        },
        "reset_transport": {
            "device_control_prevalue": EXPECTED_DEVICE_CONTROL_PREVALUE,
            "device_control_write": EXPECTED_DEVICE_CONTROL_WRITE,
            "changed_bits": (
                EXPECTED_DEVICE_CONTROL_PREVALUE ^ EXPECTED_DEVICE_CONTROL_WRITE),
            "required_changed_bits": DEVICE_CONTROL_FLR_BIT,
            "minimum_quiet_ns": MINIMUM_POST_FLR_QUIET_NS,
        },
        "driverless_decision": {
            "observer_keys": sorted(DRIVERLESS_OBSERVER_KEYS),
            "runtime_gate": (
                "load the mode-1 runtime only after the first complete "
                "snapshot classifies exact-sm124-gpc7-tpc7-tp5-disabled-target-transition"),
            "partial_result": (
                "do not load a driver; preserve evidence and cold-power recover"),
        },
        "runtime_acceptance": {
            "proof_keys": sorted(RUNTIME_PROOF_KEYS),
            "reported_sms": EXPECTED_RUNTIME_SMS,
            "observed_sms": EXPECTED_RUNTIME_SMS,
            "observed_sm_ids": [0, EXPECTED_RUNTIME_SMS - 1],
            "active_gpcs": 8,
            "active_tpcs": EXPECTED_RUNTIME_TPCS,
            "minimum_rounds": MINIMUM_RUNTIME_ROUNDS,
            "arithmetic_errors": 0,
            "xids": [],
        },
        "cold_boundaries": {
            "entry": "fresh physical-cold driverless boot after preparation",
            "exit": (
                "mandatory physical GPU power loss after every committed FLR, "
                "including accepted SM124"),
            "recovery": (
                "prove exact stock rows/gates driverlessly, restore the pinned "
                "mode-1 installation, then execute exact SM IDs 0..123"),
            "physical_cycles_for_one_attempt": 2,
        },
        "forbidden": [
            "DSOV write",
            "GPC7 defective-source write",
            "TPC source outside GPC7/TPC7 one-TPC health delta",
            "FUSECTRL PROGRAM or SENSE",
            "OTP or RIR operation",
            "EEPROM, VBIOS, or flash write",
            "secondary-bus reset",
            "driver load after a stock, partial, or unexplained driverless tuple",
            "in-place volatile topology cleanup after FLR",
        ],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stream-only", action="store_true")
    args = parser.parse_args(argv)
    document = validate_stream() if args.stream_only else plan()
    print(json.dumps(document, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
