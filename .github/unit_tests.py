"""Run one CI partition. New unit modules run in the CLI job by default."""

import argparse
import os
import sys


# Modules using the extension or compiling standalone Mojo test programs can
# start before the CLI binary is available. Keep each compiled fixture on one
# worker. The large session and builder programs each get their own runner.
GROUPS = {
    "python": ["openseespy", "run_python_benchmarks"],
    "session": ["case_session_mojo"],
    "builder": ["opensees_builder_mojo"],
    "numerics": [
        "analysis_domain",
        "analysis_profile",
        "case_input_native_mojo",
        "json_cache_mojo",
        "json_native_mojo",
        "native_precheck_mojo",
        "nonlinear_history_mojo",
        "simd_math_mojo",
        "sparse_eigen_mojo",
        "sparse_ldlt_mojo",
        "stage_loads",
    ],
    "materials": [
        "concrete_s_parity",
        "damper_fatigue_parity",
        "py_tz_qz_parity",
        "run_material_compare",
        "uniaxial_catalogue_mojo",
        "uniaxial_epsilon_parity",
    ],
    "elements": [
        "continuum_mojo",
        "fiber_trial_mojo",
        "pml",
        "recorder",
        "recorder_text",
        "soil_multi_yield_parity",
        "wall_materials_and_element",
    ],
}


def pytest_args(group: str) -> list[str]:
    groups = {
        name: [f"tests/unit/test_{module}.py" for module in modules]
        for name, modules in GROUPS.items()
    }
    if group == "cli":
        return [
            "-n",
            "4",
            "tests/unit",
            "tests/validation/test_json_cases.py",
            *(f"--ignore={path}" for paths in groups.values() for path in paths),
        ]
    workers = ["-n", "2", "--dist=loadfile"] if len(groups[group]) > 1 else []
    return [*workers, *groups[group]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=[*GROUPS, "cli"])
    args = parser.parse_args()
    os.execv(
        sys.executable,
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--durations=15",
            *pytest_args(args.group),
        ],
    )
