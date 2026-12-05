"""Test suite and shared fixture locations."""

import os
import unittest
from pathlib import Path

import nvparadise
from nvparadise.files import build_input_directory

PROJECT_ROOT = Path(nvparadise.__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"

requires_build_inputs = unittest.skipUnless(
    build_input_directory(PROJECT_ROOT).is_dir(),
    "pinned build inputs are not present; run `make inputs` (see README, Build from source)",
)
requires_root = unittest.skipUnless(
    os.geteuid() == 0, "checks root-owned files; run the tests as root to include"
)
