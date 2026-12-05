"""Unified status must keep configuration, boot evidence and measurements separate."""

import copy
import re
import unittest

from nvparadise.branding import render_result

PCI = "0000:01:00.0"
OTHER = "0000:02:00.0"


def plain(value):
    return " ".join(value.replace("│", " ").split())


def comparison(comparable=True):
    return {
        "comparable": comparable,
        "metrics": [
            {
                "kind": "fp16",
                "before_rate": 40.0,
                "after_rate": 80.0,
                "ratio": 2.0,
                "percent_change": 100.0,
                "unit": "TFLOP/s",
            }
        ],
        "reasons": [],
        "warnings": [],
    }


def gpu():
    return {
        "pci": PCI,
        "name": "RTX 3080",
        "device": "2206",
        "profile": "rtx3080",
        "present": True,
        "features": ["FP16 Tensor issue rate"],
        "support": {
            "code": "supported",
            "label": "Supported control",
            "evidence": "Qualification pending",
        },
        "configured": True,
        "boot_state": {"code": "awaiting_boot", "label": "Awaiting cold boot"},
        "readiness": {"code": "blocked", "label": "Power cycle required"},
        "prerequisites": [],
        "blockers": [],
        "benchmark": {
            "mode": "unlock",
            "baseline": "valid",
            "baseline_label": "Passing baseline saved",
            "comparison": "not_recorded",
            "comparison_label": "After benchmark not recorded",
            "metrics": [],
            "reasons": [],
        },
        "next": f"Fully power off and restore power, then run nvparadise overview --pci {PCI}",
    }


def workflow():
    return {
        "status": "guided-workflow",
        "pci": PCI,
        "gpu": "RTX 3080",
        "profile": "rtx3080",
        "kind": "tensor",
        "stage": "awaiting_boot",
        "stage_label": "Waiting for cold boot",
        "next_action": "verify",
        "next": f"Run sudo nvparadise workflow resume --pci {PCI}",
        "blockers": [],
        "reboot_required": True,
        "benchmark_mode": "unlock",
    }


class GuidedRenderingTests(unittest.TestCase):
    def test_overview_shows_hottest_memory_and_detailed_channels(self):
        device = gpu()
        device["vram_temperatures"] = [
            {"label": "HBM A", "celsius": 64.5},
            {"label": "HBM B", "celsius": 71.0},
        ]
        report = {"status": "gpu-overview", "devices": [device]}
        compact = plain(render_result(report, color=False))
        detailed = plain(render_result({**report, "detailed": True}, color=False))
        self.assertIn("VRAM hottest 71 °C", compact)
        self.assertIn("VRAM HBM A 64.5 °C", detailed)
        self.assertIn("VRAM HBM B 71 °C", detailed)

    def test_overview_separates_staged_state_from_boot_and_performance(self):
        report = {
            "status": "gpu-overview",
            "devices": [gpu()],
            "errors": [],
            "notes": [],
        }
        rendered = plain(render_result(report, color=False))
        for expected in (
            "Status Set up; full power cycle needed",
            "Baseline saved; after result pending",
            "Fully power off",
        ):
            self.assertIn(expected, rendered)
        self.assertNotIn("Boot unlock confirmed", rendered)
        self.assertNotIn("+100.0%", rendered)
        detailed = plain(render_result({**report, "detailed": True}, color=False))
        for expected in (
            "Configured Enabled / staged",
            "Boot evidence Awaiting cold boot",
            "Passing baseline saved",
            "After benchmark not recorded",
            "Qualification pending",
        ):
            self.assertIn(expected, detailed)

    def test_overview_marks_a_card_that_is_due_for_sm_tuning(self):
        device = {
            **gpu(),
            "name": "CMP 170HX 10 GB",
            "device": "2082",
            "profile": "cmp170hx",
            "sm_tuning": "due",
            "boot_state": {
                "code": "sm_tuning_due",
                "label": "The armed SM topology is ready; SM tuning has not finished",
            },
            "readiness": {
                "code": "sm_tuning_due",
                "label": "Configured; continue SM tuning with unlock --all",
            },
            "next": "sudo nvparadise unlock --all",
        }
        report = {
            "status": "gpu-overview",
            "devices": [device],
            "errors": [],
            "notes": [],
        }
        rendered = plain(render_result(report, color=False))
        self.assertIn("Status SM tuning due", rendered)
        self.assertIn("sudo nvparadise unlock --all", rendered)
        self.assertNotIn("full power cycle needed", rendered)

    def test_overview_retains_absent_gpu_and_backend_error_with_other_cards(self):
        absent = {
            **gpu(),
            "pci": OTHER,
            "present": False,
            "configured": None,
            "boot_state": {"code": "unknown", "label": "Could not read boot evidence"},
        }
        rendered = plain(
            render_result(
                {
                    "status": "gpu-overview",
                    "devices": [gpu(), absent],
                    "errors": ["CMP state unreadable"],
                    "notes": [],
                },
                color=False,
            )
        )
        for expected in (
            PCI,
            OTHER,
            "Not detected",
            "CMP state unreadable",
            "saved information retained",
        ):
            self.assertIn(expected, rendered)

    def test_unknown_prerequisite_is_visible_and_does_not_become_ready(self):
        device = gpu()
        device["present"] = None
        device["prerequisites"] = [
            {
                "key": "headers",
                "state": "missing",
                "detail": "Kernel headers are missing",
            },
            {
                "key": "secure_boot",
                "state": "unknown",
                "detail": "Cannot read Secure Boot state",
            },
        ]
        rendered = plain(
            render_result({"status": "gpu-overview", "devices": [device]}, color=False)
        )
        self.assertIn("Kernel headers are missing", rendered)
        self.assertIn("Cannot read Secure Boot state", rendered)
        self.assertIn("GPU presence unknown", rendered)

    def test_guided_cold_boot_state_has_resumable_command_without_success_claim(self):
        rendered = plain(render_result(workflow(), color=False))
        self.assertIn("Waiting for cold boot", rendered)
        self.assertIn("Required; fully power off and restore GPU power", rendered)
        self.assertIn(f"sudo nvparadise workflow resume --pci {PCI}", rendered)
        self.assertNotIn("Comparable runs", rendered)

    def test_cold_boot_progress_distinguishes_waiting_ready_and_unverified(self):
        cases = (
            (
                {"reboot_required": True, "next_action": "verify_boot"},
                "Waiting for power cycle",
            ),
            (
                {"reboot_required": False, "next_action": "verify_boot"},
                "Ready to verify boot",
            ),
            (
                {"reboot_required": False, "next_action": "blocked"},
                "Boot check needs attention",
            ),
            (
                {
                    "reboot_required": False,
                    "next_action": "verify_boot",
                    "blockers": ["GPU is absent"],
                },
                "Boot check needs attention",
            ),
            (
                {"reboot_required": True, "next_action": "blocked"},
                "Boot check needs attention",
            ),
            (
                {"reboot_required": False, "next_action": "unknown"},
                "Boot check needs attention",
            ),
            (
                {"reboot_required": None, "next_action": "verify_boot"},
                "Boot check needs attention",
            ),
        )
        for values, expected in cases:
            saved = {**workflow(), "stage": "cold_boot", **values}
            device = {**gpu(), "workflow": saved}
            for document in (saved, {"status": "gpu-overview", "devices": [device]}):
                with self.subTest(values=values, status=document["status"]):
                    rendered = plain(render_result(document, color=False))
                    self.assertIn("Progress " + expected, rendered)
                    if expected != "Ready to verify boot":
                        self.assertNotIn("Ready to verify boot", rendered)

    def test_blocked_enable_does_not_claim_it_is_ready(self):
        for blockers, action in ((["GPU identity changed"], "apply"), ([], "blocked")):
            report = {
                **workflow(),
                "stage": "apply",
                "reboot_required": False,
                "blockers": blockers,
                "next_action": action,
            }
            rendered = plain(render_result(report, color=False))
            self.assertIn("Enable needs attention", rendered)
            self.assertNotIn("Ready to enable", rendered)

    def test_failed_or_incomparable_guided_result_never_displays_stale_gains(self):
        report = workflow()
        report.update(
            stage="after",
            stage_label="After benchmark requires attention",
            reboot_required=False,
            comparison=comparison(False),
            error="Benchmark did not pass",
            blockers=["Driver changed"],
        )
        report["comparison"]["reasons"] = ["Different benchmark conditions"]
        rendered = plain(render_result(report, color=False))
        for expected in (
            "Benchmark did not pass",
            "Driver changed",
            "Different benchmark conditions",
            "comparison withheld",
        ):
            self.assertIn(expected, rendered)
        self.assertNotIn("+100.0%", rendered)
        self.assertNotIn("40.00 → 80.00", rendered)

    def test_cmp_configuration_comparison_shows_gain_without_unlock_attribution(self):
        report = workflow()
        report.update(
            kind="cmp",
            benchmark_mode="configuration",
            stage="complete",
            stage_label="Comparison saved",
            reboot_required=False,
            comparison=comparison(),
            evidence_note="Maintained driver is running; hardware unlock qualification remains pending.",
        )
        rendered = plain(render_result(report, color=False))
        self.assertIn("40.00 → 80.00 TFLOP/s; 2.00× (+100.0%)", rendered)
        self.assertIn("no unlock attribution", rendered)
        self.assertIn("current GPU not checked", rendered)
        detailed = plain(render_result({**report, "detailed": True}, color=False))
        self.assertIn("hardware unlock qualification remains pending", detailed)

    def test_overview_only_shows_explicitly_comparable_measurements(self):
        device = gpu()
        device["benchmark"].update(
            comparison="incomparable",
            comparison_label="Comparison withheld",
            metrics=comparison()["metrics"],
            reasons=["Different GPUs"],
        )
        report = {"status": "gpu-overview", "devices": [device]}
        rendered = plain(render_result(report, color=False))
        self.assertNotIn("+100.0%", rendered)
        self.assertIn("Different GPUs", rendered)
        device["benchmark"].update(
            comparison="comparable", comparison_label="Comparable runs"
        )
        device["benchmark"]["warnings"] = [
            "Clock settings changed between measurements"
        ]
        rendered = plain(render_result(report, color=False))
        self.assertIn("+100.0%", rendered)
        self.assertIn("Clock settings changed between measurements", rendered)

    def test_overview_exposes_saved_workflow_progress_and_last_failed_attempt(self):
        device = gpu()
        device["workflow"] = workflow()
        device["workflow"].update(
            error="The after benchmark failed; previous evidence is retained",
            evidence_note="Boot confirmation and measured throughput are separate claims.",
            confirmation_token="internal-confirmation-token",
            session_id="internal-session-id",
        )
        rendered = plain(
            render_result({"status": "gpu-overview", "devices": [device]}, color=False)
        )
        for expected in (
            "Progress Waiting for cold boot",
            "The after benchmark failed",
        ):
            self.assertIn(expected, rendered)
        self.assertNotIn("separate claims", rendered)
        self.assertNotIn("internal-confirmation-token", rendered)
        self.assertNotIn("internal-session-id", rendered)

    def test_invalid_comparison_numbers_are_withheld_for_both_renderers(self):
        for invalid in (float("nan"), float("inf"), True, "200"):
            report = workflow()
            report["comparison"] = comparison()
            report["comparison"]["metrics"][0]["ratio"] = invalid
            native = {
                "status": "benchmark-comparison",
                "pci": PCI,
                "comparison": report["comparison"],
            }
            for document in (report, native):
                with self.subTest(invalid=invalid, status=document["status"]):
                    rendered = plain(render_result(document, color=False))
                    self.assertIn("rates withheld", rendered)
                    self.assertNotIn("+100.0%", rendered)

    def test_saved_workflows_are_readable_with_missing_gpu_and_partial_errors(self):
        report = workflow()
        report.update(blockers=["GPU not detected"], reboot_required=False)
        listed = {
            "status": "guided-workflows",
            "workflows": [report],
            "errors": ["One saved workflow is unreadable"],
        }
        rendered = plain(render_result(listed, color=False))
        for expected in (
            "Saved guided workflows",
            PCI,
            "GPU not detected",
            "One saved workflow is unreadable",
        ):
            self.assertIn(expected, rendered)
        empty = render_result(
            {"status": "guided-workflows", "workflows": [], "errors": []}, color=False
        )
        self.assertIn("No saved workflows", empty)

    def test_new_panels_keep_privacy_filtering_and_fixed_width(self):
        device = gpu()
        device["name"] = "RTX GPU " + "very long display name " * 8
        device["next"] = (
            "Read '/home/alice/private file' password=secret123 then check GPU-01234567-89ab-cdef-0123-456789abcdef"
        )
        document = {
            "status": "gpu-overview",
            "devices": [device],
            "errors": ["\x1b[31mhostname=private-host\x1b[0m"],
        }
        before = copy.deepcopy(document)
        for color in (False, True):
            rendered = render_result(document, color=color)
            for private in ("alice", "secret123", "private-host", "01234567"):
                self.assertNotIn(private, rendered)
            unstyled = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", rendered)
            self.assertTrue(all(len(row) == 78 for row in unstyled.splitlines() if row))
        self.assertEqual(document, before)

    def test_compact_view_hides_optional_detail_and_has_one_next_instruction(self):
        report = {
            "status": "gpu-overview",
            "devices": [gpu()],
            "notes": ["Technical inspection explanation"],
        }
        compact = plain(render_result(report, color=False))
        detailed = plain(render_result({**report, "detailed": True}, color=False))
        for text in (
            "FP16 Tensor issue rate",
            "Qualification pending",
            "Technical inspection explanation",
            "PCI identity",
        ):
            self.assertNotIn(text, compact)
            self.assertIn(text, detailed)
        self.assertLess(len(compact), len(detailed))
        self.assertEqual(compact.count(" NEXT "), 1)
        self.assertEqual(compact.count("Fully power off and restore power"), 1)

    def test_compact_status_preserves_unknown_and_unverified_states(self):
        device = gpu()
        for configured, code, label in (
            (None, "confirmed", "Setup status unknown"),
            (True, "unverified", "Set up; boot not confirmed"),
            (True, "driver_active", "Driver running; hardware unlock unverified"),
            (False, "unsupported", "No supported unlock"),
            (True, "confirmed", "Unlock confirmed this boot"),
        ):
            with self.subTest(configured=configured, code=code):
                device.update(
                    configured=configured,
                    boot_state={"code": code, "label": "Long backend label"},
                )
                rendered = plain(
                    render_result(
                        {"status": "gpu-overview", "devices": [device]}, color=False
                    )
                )
                self.assertIn(label, rendered)
                if code != "confirmed" or configured is not True:
                    self.assertNotIn("Unlock confirmed this boot", rendered)

    def test_compact_overview_shows_why_nested_comparison_was_withheld(self):
        device = gpu()
        device["benchmark"].update(
            comparison={"comparable": False, "reasons": ["Driver versions differ"]},
            comparison_label="Comparison withheld",
        )
        result = render_result(
            {"status": "gpu-overview", "devices": [device]}, color=False
        )
        self.assertIn("Comparison withheld", result)
        self.assertIn("Driver versions differ", result)

    def test_compact_and_detailed_views_keep_all_recovery_and_comparison_warnings(self):
        device = gpu()
        device["blockers"] = ["Resolve the pending driver transaction first"]
        device["prerequisites"] = [
            {"state": "unknown", "detail": "Cannot verify kernel headers"}
        ]
        device["benchmark"].update(
            comparison="incomparable",
            comparison_label="Comparison withheld",
            reasons=["GPU identities differ"],
            warnings=["Power limits differ"],
        )
        report = {
            "status": "gpu-overview",
            "devices": [device],
            "errors": ["One state file is unreadable"],
            "warnings": [
                "A maintained driver remains installed without a matching GPU; inspect driver status"
            ],
        }
        for detailed in (False, True):
            rendered = plain(
                render_result({**report, "detailed": detailed}, color=False)
            )
            for message in [
                *device["blockers"],
                "Cannot verify kernel headers",
                "GPU identities differ",
                "Power limits differ",
                *report["errors"],
                *report["warnings"],
            ]:
                self.assertIn(message, rendered)
            self.assertNotIn("+100.0%", rendered)

    def test_list_detail_flag_reveals_evidence_without_changing_next_action(self):
        saved = workflow()
        saved["evidence_note"] = "Exact backend identity and private source details"
        report = {"status": "guided-workflows", "workflows": [saved], "errors": []}
        compact = plain(render_result(report, color=False))
        detailed = plain(render_result({**report, "detailed": True}, color=False))
        self.assertNotIn(saved["evidence_note"], compact)
        self.assertIn(saved["evidence_note"], detailed)
        self.assertIn(saved["next"], compact)
        self.assertIn(saved["next"], detailed)

    def test_no_gpu_summary_retains_orphaned_driver_recovery_message(self):
        message = (
            "A maintained driver remains installed; inspect nvparadise driver status"
        )
        rendered = plain(
            render_result(
                {"status": "gpu-overview", "devices": [], "warnings": [message]},
                color=False,
            )
        )
        self.assertIn(message, rendered)
        self.assertIn("No NVIDIA GPUs detected or saved", rendered)


if __name__ == "__main__":
    unittest.main()
