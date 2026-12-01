"""Keep wheel builds from packaging obsolete files left in build/lib."""

import sys
from tempfile import TemporaryDirectory

from setuptools import setup


if "bdist_wheel" in sys.argv and not {"--skip-build", "--keep-temp"}.intersection(sys.argv):
    with TemporaryDirectory(prefix="secpo-wheel-") as build_base:
        setup(options={"build": {"build_base": build_base}})
else:
    setup()
