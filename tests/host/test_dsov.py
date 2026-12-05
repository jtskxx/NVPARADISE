from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from nvparadise.dsov import (
    DEBUGCTRL,
    DEBUGCTRL_PLM,
    DSOV,
    EXPECTED_FUSECTRL_IDLE,
    FUSE_ACCESS_PLM,
    FUSEADDR,
    FUSECTRL,
    FUSERDATA,
    FUSEWDATA,
    RIR_ENABLE,
    RIR_RECORDS,
    HostError,
    run_dsov_controller,
    validate_stock_dsov_boundary,
)


class FakeController:
    def __init__(self, rows: dict[int, int] | None = None):
        self.rows = dict(rows or {0: 0, 1: 0})
        self.registers = {
            FUSECTRL: EXPECTED_FUSECTRL_IDLE,
            FUSEADDR: 0x1FB,
            FUSERDATA: 0,
            FUSEWDATA: 0,
            DEBUGCTRL: 0,
            DEBUGCTRL_PLM: 0xFFFFFFFF,
            FUSE_ACCESS_PLM: 0xFFFFFFFF,
            DSOV: 1,
        }
        self.programmed: list[tuple[int, int]] = []

    def read32(self, address: int) -> int:
        return self.registers.get(address, 0)

    def write32(self, address: int, value: int) -> None:
        if address == FUSECTRL:
            command = value & 3
            row = self.registers[FUSEADDR] & 0x1FF
            if command == 1:
                self.registers[FUSERDATA] = self.rows.get(row, 0)
            elif command == 2:
                record = self.registers[FUSEWDATA]
                self.rows[row] = record
                self.programmed.append((row, record))
            self.registers[FUSECTRL] = EXPECTED_FUSECTRL_IDLE
            return
        self.registers[address] = value & 0xFFFFFFFF


class CleanupFailureController(FakeController):
    def write32(self, address: int, value: int) -> None:
        if (
            address == DEBUGCTRL
            and self.registers[DEBUGCTRL] == RIR_ENABLE
            and value & RIR_ENABLE == 0
        ):
            return
        super().write32(address, value)


def stock_registers() -> dict[str, int]:
    return {
        "boot": 0x170000A1,
        "max_gpcs": 8,
        "max_tpcs": 8,
        "fusectrl": EXPECTED_FUSECTRL_IDLE,
        "dsov": 1,
        "gpc_disable": 0x85,
        "gpc_defective": 0,
        "gpc_status": 0x85,
    }


class DsovTests(unittest.TestCase):
    def test_accepts_only_exact_stock_boundary(self) -> None:
        validate_stock_dsov_boundary(stock_registers())
        registers = stock_registers()
        registers["boot"] = 0xDEADBEEF
        with self.assertRaisesRegex(HostError, "boot"):
            validate_stock_dsov_boundary(registers)

    def test_stock_boundary_allows_preinit_topology_shadow_difference(self) -> None:
        registers = stock_registers()
        registers["gpc_disable"] = 0
        registers["gpc_defective"] = 0x80
        registers["gpc_status"] = 0
        validate_stock_dsov_boundary(registers)

    def test_programs_primary_then_redundant_and_restores_window(self) -> None:
        controller = FakeController()
        result = run_dsov_controller(controller, bdf="06:00.0", execute=True)
        self.assertTrue(result["passed"])
        self.assertEqual(result["state_before"], "blank")
        self.assertEqual(result["programmed"], ["primary", "redundant"])
        self.assertEqual(
            controller.programmed,
            [(record["row"], record["record"]) for record in RIR_RECORDS],
        )
        self.assertEqual(controller.registers[DEBUGCTRL], 0)
        self.assertEqual(controller.registers[FUSEADDR] & 0x1FF, 0x1FB)

    def test_resumes_exact_primary_only_state(self) -> None:
        controller = FakeController({0: 0x0015, 1: 0})
        result = run_dsov_controller(controller, bdf="0000:06:00.0", execute=True)
        self.assertEqual(result["state_before"], "primary-armed")
        self.assertEqual(result["programmed"], ["redundant"])
        self.assertEqual(controller.programmed, [(1, 0x0095)])

    def test_fully_armed_state_is_idempotent(self) -> None:
        controller = FakeController({0: 0x0015, 1: 0x0095})
        result = run_dsov_controller(controller, bdf="0000:06:00.0", execute=True)
        self.assertEqual(result["state_before"], "both-armed")
        self.assertEqual(result["programmed"], [])
        self.assertEqual(controller.programmed, [])

    def test_conflicting_nonblank_row_refuses_permanent_write(self) -> None:
        controller = FakeController({0: 0xDEAD, 1: 0})
        with self.assertRaisesRegex(HostError, "refusing a permanent write"):
            run_dsov_controller(controller, bdf="0000:06:00.0", execute=True)
        self.assertEqual(controller.programmed, [])
        self.assertEqual(controller.registers[DEBUGCTRL], 0)
        self.assertEqual(controller.registers[FUSEADDR] & 0x1FF, 0x1FB)

    def test_audit_never_programs(self) -> None:
        controller = FakeController()
        result = run_dsov_controller(controller, bdf="0000:06:00.0", execute=False)
        self.assertEqual(result["state_before"], "blank")
        self.assertEqual(result["programmed"], [])
        self.assertEqual(controller.programmed, [])

    def test_cleanup_failure_receipt_never_claims_passed(self) -> None:
        controller = CleanupFailureController()
        with tempfile.TemporaryDirectory() as directory:
            receipt = Path(directory) / "receipt.json"
            with self.assertRaisesRegex(HostError, "cleanup failed"):
                run_dsov_controller(
                    controller,
                    bdf="0000:06:00.0",
                    execute=False,
                    receipt_path=receipt,
                )
            document = json.loads(receipt.read_text())
        self.assertFalse(document["passed"])
        self.assertFalse(document["cleanup"]["passed"])


if __name__ == "__main__":
    unittest.main()
