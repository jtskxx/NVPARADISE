"""Include the same offline assets in an installed package and native release."""

import sys
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.command.sdist import sdist
from wheel.bdist_wheel import bdist_wheel

# PEP 517 does not require the source directory on sys.path.
PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT))
from nvparadise.gpus import model_profile_names
from tools.package_files import (
    APPLICATION_ASSETS,
    application_sources,
)


class BuildWithAssets(build_py):
    def run(self):
        from tools.build_executable import clean_package_build, stage_package_artifacts

        # Validate package inputs before setuptools can follow a source link.
        application_sources(PROJECT / "nvparadise")
        destination = Path(self.build_lib)
        clean_package_build(destination)
        super().run()
        stage_package_artifacts(destination)


class LinuxRuntimeWheel(bdist_wheel):
    def finalize_options(self):
        super().finalize_options()
        # The embedded runtime contains Linux x86_64 executables.
        self.root_is_pure = False

    def get_tag(self):
        return "py3", "none", "linux_x86_64"


class SourceDistribution(sdist):
    def make_release_tree(self, base_dir, files):
        from nvparadise.cmp_driver import load_source
        from tools.pack_source import offline_input_files, project_source_files

        driver = load_source(PROJECT)
        names = [str(rel) for rel, _ in project_source_files(PROJECT, driver["files"])]
        bundled = PROJECT / "build-inputs"
        if bundled.is_dir():
            for rel, _, _ in offline_input_files(
                PROJECT, bundled, driver, require_all=False
            ):
                names.append(str(rel))
        # setuptools adds PKG-INFO and setup.cfg to this selected source tree.
        super().make_release_tree(base_dir, sorted(names))


setup(
    package_data={
        "nvparadise": list(APPLICATION_ASSETS),
        "nvparadise.gpus": list(model_profile_names()),
    },
    cmdclass={
        "build_py": BuildWithAssets,
        "bdist_wheel": LinuxRuntimeWheel,
        "sdist": SourceDistribution,
    },
)
