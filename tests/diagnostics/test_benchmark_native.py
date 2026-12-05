"""Validate native instruction dimensions and reject misleading throughput evidence."""

import copy
import json
import struct
import unittest

from nvparadise.assets import tensor_bench as probe
from nvparadise.benchmark_report import validate_report
from tests import FIXTURES
from tests.fixtures.benchmark import native_fixture


class NativeBenchmarkTests(unittest.TestCase):
    def test_ada_old_driver_is_rejected_before_workloads(self):
        cuda = probe.CUDA.__new__(probe.CUDA)

        def call(name, *args):
            if name == "cuDeviceGetAttribute":
                args[0]._obj.value = {16: 128, 75: 8, 76: 9}[args[1]]
            elif name == "cuDeviceGetName":
                args[0].value = b"Test GPU"
            elif name == "cuDriverGetVersion":
                args[0]._obj.value = 12020

        cuda.call = call
        with self.assertRaisesRegex(RuntimeError, "CUDA 12.4"):
            cuda.identify("0000:01:00.0")

    def test_real_4090_protocol5_report_and_fp8_promotion_contract(self):
        report = json.loads((FIXTURES / "ada-protocol-v5.json").read_text())
        validate_report(report, saved=False)
        self.assertEqual(
            report["protocol"]["workloads"]["fp8"]["promotion_interval"], 32
        )
        report["protocol"]["workloads"]["fp8"].pop("promotion_interval")
        with self.assertRaisesRegex(ValueError, "protocol"):
            validate_report(report, saved=False)

    def test_architecture_workloads_and_operation_counts(self):
        expected = {
            (7, 5): {"fp16", "int8"},
            (8, 0): {"fp16", "bf16", "int8", "tf32"},
            (8, 6): {"fp16", "bf16", "int8", "tf32"},
            (8, 9): {"fp16", "bf16", "int8", "tf32", "fp8"},
        }
        for capability, kinds in expected.items():
            before, after = native_fixture(capability)
            self.assertEqual(set(before["metrics"]), kinds)
            validate_report(before)
            validate_report(after)
            for kind in kinds:
                ptx = probe.make_native_ptx(capability, kind).decode()
                self.assertIn(".target sm_" + "".join(map(str, capability)), ptx)
                self.assertNotIn("block_scale", ptx)
                self.assertNotIn(".sp.", ptx)
        # Equal block count: Turing's integer tile is a quarter of Ampere's.
        self.assertEqual(
            probe.native_operations_per_launch(1, (8, 6), "int8"),
            4 * probe.native_operations_per_launch(1, (7, 5), "int8"),
        )
        self.assertIn(b".version 8.4", probe.make_native_ptx((8, 9), "fp8"))
        with self.assertRaises(ValueError):
            probe.make_native_ptx((12, 0), "fp16")

    def test_every_output_including_negative_and_last_element_is_checked(self):
        for capability in ((7, 5), (8, 0), (8, 6), (8, 9)):
            for kind, workload in probe.native_workloads(capability).items():
                m, n, k = workload["matrix"]
                count = 4 * (m * n // 32)
                fmt = "<" + ("i" if kind == "int8" else "f")
                for negative in (False, True):
                    # Independent expected dot products: integer 2*1, floating 1*0.5.
                    dot = (
                        k
                        * (2 if kind == "int8" else 0.5)
                        * 8192
                        * (-1 if negative else 1)
                    )
                    raw = b"".join(
                        struct.pack(fmt, (thread & 255) + index + dot)
                        for thread in range(259)
                        for index in range(count)
                    )
                    self.assertEqual(
                        probe.check_native_output(raw, 259, capability, kind, negative),
                        0,
                    )
                    damaged = raw[:-4] + struct.pack(fmt, 0)
                    self.assertEqual(
                        probe.check_native_output(
                            damaged, 259, capability, kind, negative
                        ),
                        1,
                    )
                    with self.assertRaises(ValueError):
                        probe.check_native_output(
                            raw[:-4], 259, capability, kind, negative
                        )

    def test_report_rejects_wrong_shape_native_architecture_or_incomplete_checks(self):
        original, _ = native_fixture((7, 5))
        for mutate in (
            lambda d: d["protocol"]["workloads"]["int8"].update(matrix=[16, 8, 32]),
            lambda d: d["metrics"]["int8"]["function_attributes"].update(
                binary_architecture=86
            ),
            lambda d: d["metrics"]["fp16"]["function_attributes"].update(local_bytes=4),
            lambda d: d["metrics"]["int8"]["samples"][0].update(checked_values=1),
            lambda d: d["metrics"]["int8"].update(operations_per_launch=1),
            lambda d: d["metrics"].pop("int8"),
        ):
            report = copy.deepcopy(original)
            mutate(report)
            with self.assertRaises(ValueError):
                validate_report(report)
