import re
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.bdist_wheel import bdist_wheel


class StrutDistribution(Distribution):
    def has_ext_modules(self):
        return True


class StrutWheel(bdist_wheel):
    def get_tag(self):
        _, _, platform = super().get_tag()
        return "py3", "none", platform

    def run(self):
        packages = Path("src/python")
        if not all(
            (packages / path).is_file()
            for path in (
                "strut/_native.so",
                "strut/strut",
                "strut/lib/libstrut_amd.so",
                "strut/lib/tcl9.0/init.tcl",
                "strut_gui/__init__.py",
                "strut_gui/serve.py",
                "strut_gui/engine/probe.tcl",
                "strut_gui/web/dist/index.html",
                "strut_gui/web/dist/src/main.js",
            )
        ):
            raise RuntimeError(
                "Build the release wheel with uv run python -m scripts.release.bundle_cli"
            )
        super().run()


REPO = "https://github.com/nathanaelrea/strut"


def pypi_readme() -> str:
    """Point README's relative links at GitHub so they work on PyPI."""
    text = Path("README.md").read_text(encoding="utf-8")
    text = re.sub(r'((?:src|srcset)=")(?:\./)?(?=[\w-])', rf"\1{REPO}/raw/main/", text)
    text = re.sub(
        r'(href="|\]\()(?:\./)?(?=[\w-][^:"()]*[")#])', rf"\1{REPO}/blob/main/", text
    )
    return text


setup(
    distclass=StrutDistribution,
    cmdclass={"bdist_wheel": StrutWheel},
    long_description=pypi_readme(),
    long_description_content_type="text/markdown",
)
