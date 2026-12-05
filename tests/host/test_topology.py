from __future__ import annotations

import io
import unittest

from nvparadise.topology import (
    TopologyError,
    animate_topology,
    render_topology,
    topology_model,
    tuning_topology_model,
)


def report(mask: int = 0x22) -> dict:
    gpcs = []
    for index in range(8):
        gpc_mask = mask if index == 7 else 0
        gpcs.append(
            {
                "gpc": index,
                "active": True,
                "defective": index == 7,
                "opt": gpc_mask,
                "ctrl": 0,
                "status": gpc_mask,
                "sms": 12 if index == 7 else 16,
            }
        )
    return {
        "pci": "0000:06:00.0",
        "hardware_sms": 124,
        "gpcs": gpcs,
        "cuda": {"reported_sms": 124, "device_name": "NVIDIA CMP 170HX"},
    }


class TopologyTests(unittest.TestCase):
    def test_builds_exact_gpc_tpc_sm_model(self) -> None:
        model = topology_model(report())
        self.assertEqual(model["hardware_sms"], 124)
        self.assertEqual(model["gpcs"][7]["disabled_tpc_mask"], 0x22)
        self.assertEqual(model["gpcs"][7]["sms"], 12)
        self.assertFalse(model["gpcs"][7]["tpcs"][1]["enabled"])
        self.assertFalse(model["gpcs"][7]["tpcs"][5]["enabled"])

    def test_render_labels_visualization_and_gpcs(self) -> None:
        rendered = render_topology(topology_model(report()))
        self.assertIn("VISUALIZATION ONLY", rendered)
        self.assertIn("GPC7", rendered)
        self.assertIn("ACTIVE 124 SM", rendered)

    def test_non_tty_animation_emits_final_frame_only(self) -> None:
        stream = io.StringIO()
        animate_topology(topology_model(report()), stream=stream, delay_seconds=0)
        self.assertEqual(stream.getvalue().count("DETECTED TOPOLOGY"), 1)

    def test_tuning_animation_uses_audited_recovery_masks(self) -> None:
        model = tuning_topology_model(78, "0000:06:00.0")
        rendered = render_topology(model)
        self.assertEqual(model["hardware_sms"], 78)
        self.assertEqual(model["gpcs"][0]["disabled_tpc_mask"], 0xFE)
        self.assertEqual(model["gpcs"][7]["disabled_tpc_mask"], 0xFF)
        self.assertIn("AUDITED PACKAGE TARGET", rendered)
        self.assertIn("PACKAGE TARGET 78 SM", rendered)

    def test_tuning_animation_does_not_invent_zero_shadow_defect(self) -> None:
        model = tuning_topology_model(
            78,
            "0000:06:00.0",
            (0, 2, 1, 6, 3, 4, 7, 5),
            0,
        )
        self.assertFalse(any(gpc["defective"] for gpc in model["gpcs"]))

    def test_tuning_preview_uses_exact_package_mask(self) -> None:
        model = tuning_topology_model(126, topology_model(report())["pci"])
        self.assertEqual(model["hardware_sms"], 126)
        self.assertEqual(model["gpcs"][7]["disabled_tpc_mask"], 0x02)
        self.assertEqual(model["gpcs"][7]["sms"], 14)

    def test_rejects_inconsistent_probe_counts(self) -> None:
        bad = report()
        bad["hardware_sms"] = 126
        with self.assertRaises(TopologyError):
            topology_model(bad)

    def test_malformed_indices_and_masks_have_controlled_errors(self) -> None:
        for field, value in (
            ("gpc", "0"),
            ("gpc", True),
            ("gpc", None),
            ("opt", -1),
            ("ctrl", 1 << 32),
            ("status", False),
        ):
            bad = report()
            bad["gpcs"][0][field] = value
            with (
                self.subTest(field=field, value=value),
                self.assertRaises(TopologyError),
            ):
                topology_model(bad)
        with self.assertRaises(TopologyError):
            topology_model([])


if __name__ == "__main__":
    unittest.main()
