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
        package = Path("src/python/strut")
        if not all(
            (package / path).is_file()
            for path in (
                "_native.so",
                "strut",
                "lib/libstrut_amd.so",
                "lib/tcl9.0/init.tcl",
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
