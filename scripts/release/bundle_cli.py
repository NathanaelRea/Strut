"""Build and verify the Linux wheel and standalone CLI release."""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from importlib.metadata import distribution
from pathlib import Path

from scripts.mojo_target import calibration_module

ROOT = Path(__file__).resolve().parents[2]
PYTHON_SOURCE = ROOT / "src/python/strut"
GUI_SOURCE = ROOT / "gui"
TCL_DSO = "libtcl9.0.so"
MODULAR_DSOS = (
    "libKGENCompilerRTShared.so",
    "libAsyncRTRuntimeGlobals.so",
    "libMSupportGlobals.so",
)
AMD_DSO = "libstrut_amd.so"
CONFIG_DSO = "libstrut_suitesparseconfig.so"
PLATFORM_TAG = "manylinux_2_35_x86_64"
AUDITWHEEL = ("uvx", "--python", "3.12", "--with", "patchelf", "auditwheel@6.8.2")
PATCHELF = ("uvx", "--python", "3.12", "patchelf")


def run(*args, **kwargs):
    return subprocess.run(args, check=True, text=True, **kwargs)


def patchelf(*args):
    return run(*PATCHELF, *args, capture_output=True).stdout.strip()


def build_native(version):
    env = {
        **os.environ,
        "STRUT_MOJO_ASSERT": "none",
        "STRUT_GPU_PLUGIN_BUILD": "1",
        "STRUT_PROFILE": "0",
        "STRUT_VERSION": version,
        # The CLI will find the Tcl scripts alongside the packaged executable.
        "STRUT_TCL_LIBRARY": "",
    }
    build = ("uv", "run", "--locked", "python", "scripts/build_mojo_solver.py")
    for target in ("v3", "v4"):
        run(*build, "--shared", target, cwd=ROOT, env=env)


def prepare_elf(source, target, rpath, *, strip=False):
    shutil.copy2(source, target)
    if strip:
        run("strip", "--strip-unneeded", target)
    for needed in patchelf("--print-needed", target).splitlines():
        # On a workstation with MAX installed, Mojo adds GPU bindings even
        # to a CPU host that references none of their symbols. Only the
        # locally built plugin should depend on this optional library.
        if needed == "libAsyncRTMojoBindings.so":
            symbols = run("nm", "-Du", target, capture_output=True).stdout
            if " U AsyncRT_" in symbols:
                raise ValueError(f"{target} references GPU APIs directly")
            patchelf("--remove-needed", needed, target)
        elif needed.startswith("/") and Path(needed).name == TCL_DSO:
            patchelf("--replace-needed", needed, TCL_DSO, target)
    patchelf("--set-rpath", rpath, target)


def copy_amd(amd, lib):
    # auditwheel cannot see the dlopen of AMD. Give both libraries private
    # names so importing another SuiteSparse consumer cannot select them.
    config = next(
        (
            name
            for name in patchelf("--print-needed", amd).splitlines()
            if name.startswith("libsuitesparseconfig.so.")
        ),
        None,
    )
    if config is None:
        raise ValueError(f"{amd} has no SuiteSparse_config dependency")
    prepare_elf(amd, lib / AMD_DSO, "$ORIGIN", strip=True)
    prepare_elf(amd.with_name(config), lib / CONFIG_DSO, "$ORIGIN", strip=True)
    patchelf("--set-soname", AMD_DSO, lib / AMD_DSO)
    patchelf("--set-soname", CONFIG_DSO, lib / CONFIG_DSO)
    patchelf("--replace-needed", config, CONFIG_DSO, lib / AMD_DSO)


def make_tarball(bundle, output):
    launcher = bundle / "bin/strut"
    launcher.parent.mkdir()
    shutil.copyfile(Path(__file__).with_name("strut"), launcher)
    launcher.chmod(0o755)
    shutil.copy2(ROOT / "COPYRIGHT.md", bundle / "LICENSE")
    shutil.copy2(ROOT / "THIRD_PARTY_NOTICES.md", bundle)
    shutil.copytree(ROOT / "licenses", bundle / "licenses")
    (bundle / "README.txt").write_text(
        "Strut needs Linux x86_64, glibc 2.35+ and an x86-64-v3 CPU (AVX2).\n"
        "Run bin/strut Example1.tcl or symlink bin/strut into a directory on PATH.\n"
        "Keep the extracted files together. Delete the directory to uninstall.\n",
        encoding="utf-8",
    )
    tarball = output / f"{bundle.name}.tar.gz"
    with tarfile.open(tarball, "w:gz") as archive:
        archive.add(bundle, arcname=bundle.name)
    checksum = hashlib.sha256(tarball.read_bytes()).hexdigest()
    tarball.with_suffix(".gz.sha256").write_text(
        f"{checksum}  {tarball.name}\n", encoding="ascii"
    )


def stage_gui(stage: Path, *, source: Path = GUI_SOURCE) -> Path:
    """Copy the GUI and its already-built frontend into a wheel source tree."""
    dist = source / "web/dist"
    notices = ("OFL-IBM-Plex-Sans.txt", "OFL-IBM-Plex-Mono.txt")
    if not all(
        (dist / path).is_file()
        for path in (
            "index.html",
            "src/main.js",
            *(f"fonts/{name}" for name in notices),
        )
    ):
        raise RuntimeError(
            "Build the GUI with pnpm install --frozen-lockfile and pnpm build in gui/web"
        )

    package = stage / "src/python/strut_gui"
    shutil.copytree(
        source / "strut_gui",
        package,
        ignore=shutil.ignore_patterns("__pycache__", "web"),
    )
    shutil.copytree(
        dist,
        package / "web/dist",
        ignore=shutil.ignore_patterns("kit.html", "kit-*.js", "kit-*.css"),
    )
    gui_license = stage / "gui/LICENSE"
    gui_license.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source / "LICENSE", gui_license)
    licenses = stage / "licenses"
    licenses.mkdir(exist_ok=True)
    for name in notices:
        shutil.copy2(dist / "fonts" / name, licenses / name)
    return package


def stage_gpu_sources(package: Path) -> None:
    """Copy the Mojo sources needed to compile the GPU plugin from the wheel."""
    source = ROOT / "src/mojo"
    device = source / "gpu_targets/device"
    if not (device / "plugin.mojo").is_file():
        raise FileNotFoundError(device / "plugin.mojo")

    gpu_source = package / "gpu_src"
    shutil.copytree(device, gpu_source)
    for name in (
        "gpu_plugin_api.mojo",
        "tuning/__init__.mojo",
        "tuning/gpu.mojo",
        "tuning/memory.mojo",
        "tuning/calibration.json",
        "sections/steel02_simd.mojo",
        "sections/concrete_simd.mojo",
        "simd_math.mojo",
        "solver/huge_pages.mojo",
        "solver/panel_update.mojo",
    ):
        target = gpu_source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / name, target)

    # The checkout's package initializers import CPU solver code.
    for name in ("sections", "solver"):
        (gpu_source / name / "__init__.mojo").write_text("", encoding="utf-8")


def stage_cpu_sources(package: Path) -> None:
    """Stage the entry points and packages for local CPU specialization."""
    source = ROOT / "src/mojo"
    cpu_source = package / "cpu_src"
    shutil.copytree(
        source,
        cpu_source,
        ignore=shutil.ignore_patterns(
            "*.md",
            "device",
            "benchmarks_micro.mojo",
            "material_compare_micro.mojo",
            "micro_case_input.mojo",
            "section_path.mojo",
        ),
    )
    calibration_module(source / "tuning/calibration.json", cpu_source)
    run(
        "uv",
        "run",
        "--locked",
        "mojo",
        "precompile",
        cpu_source / "materials",
        "-I",
        cpu_source,
        "-I",
        cpu_source / "gpu_targets/host",
        "-o",
        cpu_source / "materials.mojoc",
        cwd=ROOT,
    )
    shutil.rmtree(cpu_source / "materials")


def make_wheel(stage, bundle, output, version):
    for name in (
        "pyproject.toml",
        "setup.py",
        "README.md",
        "COPYRIGHT.md",
        "THIRD_PARTY_NOTICES.md",
    ):
        shutil.copy2(ROOT / name, stage)
    shutil.copytree(ROOT / "licenses", stage / "licenses")
    stage_gui(stage)
    package = stage / "src/python/strut"
    shutil.copytree(
        PYTHON_SOURCE, package, ignore=shutil.ignore_patterns("__pycache__", "*.so")
    )
    stage_cpu_sources(package)
    stage_gpu_sources(package)
    shutil.copyfile(ROOT / "scripts/gpu_guard.py", package / "_gpu_guard.py")
    shutil.copy2(bundle / "_native.so", package / "_native.so")
    shutil.copytree(bundle / "v4", package / "v4")
    shutil.copy2(bundle / "strut-native", package / "strut")
    lib = bundle / "lib"
    # AMD and its dependency stay in strut/lib. auditwheel grafts the linked
    # Tcl and Mojo DSOs from the bundle's lib into the wheel's shared DSO dir.
    shutil.copytree(
        lib,
        package / "lib",
        ignore=lambda src, names: {TCL_DSO, *MODULAR_DSOS} & set(names),
    )
    raw = stage / "dist"
    # The staged source has no Git metadata. Carry over the checkout's version.
    env = {**os.environ, "SETUPTOOLS_SCM_PRETEND_VERSION_FOR_STRUT_FEA": version}
    run("uv", "build", "--wheel", "--out-dir", raw, stage, env=env)
    env = {**os.environ, "LD_LIBRARY_PATH": str(lib)}
    run(
        *AUDITWHEEL,
        "repair",
        "--plat",
        PLATFORM_TAG,
        "--only-plat",
        "--strip",
        "--wheel-dir",
        output,
        next(raw.glob("*.whl")),
        env=env,
    )


def check_elfs(root):
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        with path.open("rb") as file:
            if file.read(4) != b"\x7fELF":
                continue
        print(f"\n{root.name}/{path.relative_to(root)}", flush=True)
        dynamic = run("readelf", "-d", path, capture_output=True).stdout
        for line in dynamic.splitlines():
            if "(NEEDED)" in line:
                if "/" in line.split("[", 1)[1]:
                    raise ValueError(f"{path} has a path in DT_NEEDED: {line}")
            elif "(RUNPATH)" in line or "(RPATH)" in line:
                paths = line.split("[", 1)[1].rstrip("]").split(":")
                for entry in paths:
                    if entry != "$ORIGIN" and not entry.startswith("$ORIGIN/"):
                        raise ValueError(
                            f"{path} has a non-relative search path: {line}"
                        )
                    resolved = (
                        path.parent / entry.removeprefix("$ORIGIN").lstrip("/")
                    ).resolve()
                    if not resolved.is_relative_to(root) or not resolved.is_dir():
                        raise ValueError(
                            f"{path} has a search path outside the artifact: {line}"
                        )
            else:
                continue
            print(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage-gui",
        type=Path,
        metavar="WHEEL_SOURCE",
        help="stage the GUI in a wheel source tree without building native code",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "dist/release")
    parser.add_argument(
        "--amd", type=Path, default=Path("/usr/lib/x86_64-linux-gnu/libamd.so.2")
    )
    parser.add_argument(
        "--skip-build", action="store_true", help="package the existing native builds"
    )
    args = parser.parse_args()
    if args.stage_gui is not None:
        stage_gui(args.stage_gui)
        return
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    version = run(
        "uvx",
        "--from",
        "setuptools-scm>=8",
        "python",
        "-m",
        "setuptools_scm",
        cwd=ROOT,
        stdout=subprocess.PIPE,
    ).stdout.strip()
    with tempfile.TemporaryDirectory(prefix=".strut-release-", dir=output) as tmp:
        if not args.skip_build:
            build_native(version)
        temp = Path(tmp)
        artifacts = temp / "artifacts"
        artifacts.mkdir()
        bundle = temp / f"strut-{version}-linux-x86_64"
        lib = bundle / "lib"
        lib.mkdir(parents=True)
        run(
            "cc",
            "-O2",
            "-Wall",
            "-Werror",
            Path(__file__).with_name("strut_launcher.c"),
            "-ldl",
            "-o",
            bundle / "strut-native",
        )
        (bundle / "v4").mkdir()
        shutil.copy2(bundle / "strut-native", bundle / "v4/strut")
        for target, directory, rpath in (
            ("v3", bundle, "$ORIGIN/lib"),
            ("v4", bundle / "v4", "$ORIGIN/../lib"),
        ):
            prepare_elf(
                ROOT / f"build/strut/solver-{target}.so",
                directory / "_native.so",
                rpath,
                strip=True,
            )
        modular = distribution("mojo-compiler").locate_file("modular/lib")
        for name in MODULAR_DSOS:
            prepare_elf(modular / name, lib / name, "$ORIGIN", strip=True)
        tcl = Path(sys.base_prefix) / "lib"
        prepare_elf(tcl / TCL_DSO, lib / TCL_DSO, "$ORIGIN", strip=True)
        shutil.copytree(tcl / "tcl9.0", lib / "tcl9.0")
        copy_amd(args.amd, lib)
        check_elfs(bundle)
        make_tarball(bundle, artifacts)

        stage = temp / "wheel-source"
        stage.mkdir()
        make_wheel(stage, bundle, artifacts, version)
        wheel = artifacts / f"strut_fea-{version}-py3-none-{PLATFORM_TAG}.whl"
        run(*AUDITWHEEL, "show", wheel)
        unpacked = temp / "wheel"
        with zipfile.ZipFile(wheel) as archive:
            archive.extractall(unpacked)
        check_elfs(unpacked)
        for artifact in artifacts.iterdir():
            artifact.replace(output / artifact.name)


if __name__ == "__main__":
    main()
