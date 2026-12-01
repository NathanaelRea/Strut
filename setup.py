from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.bdist_wheel import bdist_wheel


class StrutDistribution(Distribution):
    def has_ext_modules(self):
        return True


class StrutWheel(bdist_wheel):
    def run(self):
        if not Path("src/python/strut/_native.so").is_file():
            raise RuntimeError(
                "Build the CPU extension with uv run python scripts/build_mojo_solver.py --python"
            )
        super().run()


setup(distclass=StrutDistribution, cmdclass={"bdist_wheel": StrutWheel})
