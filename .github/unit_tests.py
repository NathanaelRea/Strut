"""Run one CI partition. New unit modules go in the CLI partition by default."""

import argparse
import subprocess
import sys


GROUPS = {
    "python": ["case_session_mojo", "openseespy", "run_python_benchmarks"],
    "core": [
        "opensees_builder_mojo",
        "case_input_native_mojo",
        "analysis_domain",
        "analysis_profile",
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
        "uniaxial_catalogue_mojo",
        "recorder",
        "continuum_mojo",
        "concrete_s_parity",
        "damper_fatigue_parity",
        "fiber_trial_mojo",
        "pml",
        "py_tz_qz_parity",
        "recorder_text",
        "run_material_compare",
        "soil_multi_yield_parity",
        "uniaxial_epsilon_parity",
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
    # Keep all tests sharing a compiled fixture on the same worker.
    return ["-n", "2", "--dist=loadfile", *groups[group]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=[*GROUPS, "cli"])
    args = parser.parse_args()
    sys.exit(
        subprocess.call(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "--durations=15",
                *pytest_args(args.group),
            ]
        )
    )
