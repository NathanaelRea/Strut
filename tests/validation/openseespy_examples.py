"""Staging and headless adaptations for the pinned OpenSeesPyDoc scripts."""

import os
import re
import shutil
import sys
from pathlib import Path
from types import ModuleType

DOCS_ROOT = (
    Path(__file__).resolve().parents[1]
    / "fixtures/opensees/OpenSeesPyDoc"
    / "OpenSeesPyDoc-ce0d8f1ded3c722119c44d5b3a2073c9dce47828/pyExamples"
)
HELPERS = {
    "ReadRecord.py",
    "ReadGMFile.py",
    "plot_nonlinear_mdof_graphs.py",
    "opensees_constants.py",
}
WINDOWS_OUTPUTS = {
    "Example2b": "Data-2b",
    "Example2c": "Data-2c",
    "Example3": "Data-3-inelastic",
    "Example3b": "Data-3-inelastic",
    "InelasticFiberSection": "Data-3-inelastic",
    "Example4a": "Data-4-inelasticFiber",
    "Example4b": "Data-4-inelasticFiber",
    "Example4c": "Data-4-inelasticFiber",
    "Example4d": "Data-4-inelasticFiber",
    "InelasticFiberSectionPortal2Dframe": "Data-4-inelasticFiber",
}
SINGLE_MODE_EIGEN_EXAMPLES = {
    "Example2b.py",
    "Example2c.py",
    "Example3.py",
    "Example4a.py",
    "Example4b.py",
    "Example4c.py",
    "Example4d.py",
}


def examples():
    return {
        "doc_" + re.sub(r"[^a-z0-9]+", "_", path.stem.lower()): path
        for path in sorted(DOCS_ROOT.rglob("*.py"))
        if path.name not in HELPERS
    }


def stage_example(source, workdir):
    shutil.copytree(
        source.parent, workdir, ignore=shutil.ignore_patterns("__pycache__")
    )
    if output := WINDOWS_OUTPUTS.get(source.stem):
        (workdir / output).mkdir()
    script = workdir / source.name
    if source.name in SINGLE_MODE_EIGEN_EXAMPLES:
        # The published scripts expect a scalar from eigen(1).
        content = script.read_bytes()
        expression = b"math.pow(Lambda, 0.5)"
        if content.count(expression) != 1:
            raise ValueError(f"Unexpected eigenvalue expression in {source.name}")
        script.write_bytes(content.replace(expression, b"math.pow(Lambda[0], 0.5)"))
    if source.name == "Example4a.py":
        shutil.copyfile(workdir / "H-E12140.AT2", workdir / "H-E12140.at2")
    if source.name == "example_RotD_Spectra_Generation.py":
        for motion in sorted((workdir / "GM").glob("*.AT2")):
            shutil.copyfile(motion, workdir / motion.name)
            # ReadGMFile receives a Windows-style path from the published driver.
            shutil.copyfile(motion, workdir.parent / f"work\\{motion.name}")
    return script


def _register_module(name, **attributes):
    module = ModuleType(name)
    vars(module).update(attributes)
    sys.modules[name] = module
    if "." in name:
        parent, _, attr = name.rpartition(".")
        if parent not in sys.modules:
            _register_module(parent, __path__=[])
        setattr(sys.modules[parent], attr, module)


def configure_example(script):
    sys.path.insert(0, str(script.parent))
    sys.dont_write_bytecode = True
    os.environ["MPLBACKEND"] = "Agg"
    if script.stem in {
        "CantileverSensitivity2D_v1",
        "ElasticTruss",
        "NonlinearTruss",
        "PM4Sand_Cyc_Cal",
        "RCFrameEarthquake",
        "RCshearwall",
        "SteelFrame2D",
        "SteelFrameSensitivity2D_v1",
        "beamThermal",
        "Example4a",
        "Example4b",
        "Example4c",
        "Example4d",
        "example_RotD_Spectra_Generation",
        "example_name_spaced_nonlinear_sdof",
        "nonlinear_mdof",
    } or script.stem.startswith("demo_"):
        import matplotlib.pyplot as plt

        plt.show = plt.savefig = _no_plot

    if script.name in {
        "3DFrame_Rendering.py",
        "demo_cantilever_3el_3d.py",
        "demo_plot_fiber_section.py",
        "demo_portal_frame.py",
        "demo_portal_frame_time_history_anim.py",
        "demo_quads_4x4.py",
    }:
        _configure_visualization(script)

    # These scripts contain an author's absolute Windows working directory.
    if script.stem in WINDOWS_OUTPUTS:
        native_chdir = os.chdir

        def chdir(path):
            if path == r"C:\Opensees Python\OpenseesPy examples":
                path = script.parent
            native_chdir(path)

        os.chdir = chdir

    if script.name == "freeFieldEffective.py":
        import numpy as np

        # Restore the removed alias without changing the numeric conversion.
        np.int = lambda value: int(np.asarray(value).item())
        np.float = lambda value: float(np.asarray(value).item())

    if script.name == "nonlinear_mdof.py":
        _register_module("plot_nonlinear_mdof_graphs", plot=_no_plot)

    if script.name == "example_RotD_Spectra_Generation.py":
        import matplotlib.cbook

        from matplotlib import MatplotlibDeprecationWarning

        matplotlib.cbook.mplDeprecation = MatplotlibDeprecationWarning
        _register_module("IPython", get_ipython=lambda: None, version_info=(0, 0))


def _no_plot(*args, **kwargs):
    pass


def _configure_visualization(script):
    def no_diagram(*args, **kwargs):
        return 0.0, 0.0

    _register_module(
        "openseespy.postprocessing.Get_Rendering",
        plot_model=_no_plot,
        plot_modeshape=_no_plot,
        plot_deformedshape=_no_plot,
        createODB=_no_plot,
    )
    if script.name == "demo_quads_4x4.py":
        from opsvis import opsvis

        opsvis.plot_model = opsvis.plot_defo = opsvis.plot_stress_2d = _no_plot
        opsvis.plot_mesh_with_ips_2d = _no_plot
        sys.modules["openseespy.postprocessing"].ops_vis = opsvis
        sys.modules["openseespy.postprocessing.ops_vis"] = opsvis
    else:
        _register_module(
            "openseespy.postprocessing.ops_vis",
            plot_model=_no_plot,
            plot_defo=_no_plot,
            plot_mode_shape=_no_plot,
            plot_fiber_section=_no_plot,
            plot_extruded_shapes_3d=_no_plot,
            anim_defo=_no_plot,
            anim_mode=_no_plot,
            section_force_diagram_2d=no_diagram,
            section_force_diagram_3d=no_diagram,
        )


# These scripts cannot reach the intended analysis as published on the pinned wheel.
REFERENCE_ERRORS = {
    "doc_examplefrp": "temporarily removed from the compiled versions of OpenSees (Tcl and Py)",
    "doc_example_rotd_spectra_generation": (
        "ERROR: Invalid number of arguments to filter command: filter tag type arg1 arg2 ..."
    ),
}

MPI_EXAMPLES = {"doc_paralleltruss", "doc_paralleltruss2"}

EXAMPLE_HEAVY = {
    "doc_dambreak": "PFEM remeshing and VTK output exceeded the 60-second default limit.",
    "doc_dambreak_bg": "PFEM remeshing and VTK output exceeded the 60-second default limit.",
    "doc_dambreak3d": "3D PFEM remeshing and VTK output exceeded the 60-second default limit.",
    "doc_elasticobstacle": "PFEM remeshing and VTK output exceeded the 60-second default limit.",
    "doc_obstacle_bg": "PFEM remeshing and VTK output exceeded the 60-second default limit.",
    "doc_freefieldeffective": "Effective-stress site response exceeded the 60-second default limit.",
    "doc_rcshearwall": "The native fiber wall analysis exceeded the 60-second default limit.",
}

# Capture large traces directly from the pinned wheel. Each portal driver
# repeats over 27,000 calls, the MDOF driver records 35,001 steps and the
# SDOF parameter sweep generates about 749,000 calls.
LIVE_EXAMPLES = {
    "doc_example4a",
    "doc_example4b",
    "doc_example4c",
    "doc_example4d",
    "doc_nonlinear_mdof",
    "doc_example_name_spaced_nonlinear_sdof",
    "doc_pm4sand_cyc_cal",
}

# Keep the diagnostic specific so a different error breaks the test.
EXAMPLE_XFAIL = {
    "doc_dambreak": (
        "recorder requires -file",
        "PVD recorder, PFEM analysis, mesh, and remesh are unsupported.",
    ),
    "doc_dambreak_bg": (
        "recorder requires -file",
        "BgPVD recorder, PFEM analysis, mesh, and remesh are unsupported.",
    ),
    "doc_dambreak3d": (
        "recorder requires -file",
        "BgPVD recorder, PFEM analysis, mesh, and remesh are unsupported.",
    ),
    "doc_elasticobstacle": (
        "recorder requires -file",
        "PVD recorder, PFEM analysis, mesh, and remesh are unsupported.",
    ),
    "doc_example3": (
        "Data-3-inelastic/FCol.out mismatch at step 191",
        "The cantilever column force differs at step 191.",
    ),
    "doc_example3b": (
        "Data-3-inelastic/FCol.out mismatch at step 36",
        "The KrylovNewton retry succeeds, but column forces diverge at step 36 and displacement and base reactions at step 51.",
    ),
    "doc_example4a": (
        "call 14457 (nodeDisp).return:",
        "Portal frame displacement differs at call 14457.",
    ),
    "doc_example4b": (
        "call 19775 (nodeDisp).return:",
        "Portal frame displacement differs at call 19775 with imposed support accelerations.",
    ),
    "doc_example4c": (
        "call 6188 (nodeDisp).return:",
        "Portal frame displacement differs at call 6188 with imposed support displacements.",
    ),
    "doc_example4d": (
        "Data-4-inelasticFiber/FCol.out mismatch at step 11",
        "Portal frame column forces differ on the first transient step.",
    ),
    "doc_freefieldeffective": (
        "Gdisplacement.txt mismatch at step 11",
        "The effective-stress column first differs during plastic gravity at step 11.",
    ),
    "doc_obstacle_bg": (
        "recorder requires -file",
        "BgPVD recorder, PFEM analysis, mesh, and remesh are unsupported.",
    ),
    "doc_pile": (
        "call 1047 (nodeReaction).return[4]",
        "The bending reaction at node 261 differs by 1.63e-9, outside the existing tolerance.",
    ),
    "doc_pm4sand_cyc_cal": (
        "sp after the session opened",
        "The script adds vertical SP constraints to the open analysis after gravity loading.",
    ),
    "doc_rcshearwall": (
        "unsupported nDMaterial PlaneStressUserMaterial",
        "The PlaneStressUserMaterial factory is unsupported.",
    ),
    "doc_steelframesensitivity2d_v1": (
        "unsupported addToParameter element property",
        "The frame attaches material sensitivities to Steel01 fiber copies across forceBeamColumn elements.",
    ),
}


def default_examples():
    return sorted(
        examples().keys()
        - REFERENCE_ERRORS.keys()
        - EXAMPLE_HEAVY.keys()
        - MPI_EXAMPLES
    )


def stored_examples():
    return sorted(set(default_examples()) - LIVE_EXAMPLES)
