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
    if source.name == "Example4a.py":
        shutil.copyfile(workdir / "H-E12140.AT2", workdir / "H-E12140.at2")
    if source.name == "example_RotD_Spectra_Generation.py":
        for motion in sorted((workdir / "GM").glob("*.AT2")):
            shutil.copyfile(motion, workdir / motion.name)
            # ReadGMFile receives a Windows-style path from the published driver.
            shutil.copyfile(motion, workdir.parent / f"work\\{motion.name}")
    return workdir / source.name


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
EXAMPLE_SKIP = {
    "doc_example2b": "math.pow() receives the list returned by eigen(1).",
    "doc_example2c": "math.pow() receives the list returned by eigen(1).",
    "doc_example3": "math.pow() receives the list returned by eigen(1).",
    "doc_example4a": "math.pow() receives the list returned by eigen(1).",
    "doc_example4b": "math.pow() receives the list returned by eigen(1).",
    "doc_example4c": "math.pow() receives the list returned by eigen(1).",
    "doc_example4d": "math.pow() receives the list returned by eigen(1).",
    "doc_examplefrp": "The 3.8.0 binary rejects the withdrawn FRPConfinedConcrete material.",
    "doc_example_rotd_spectra_generation": "The wildcard ops import shadows Python filter; ReadGMFile invokes the OpenSees reliability command with two arguments.",
    "doc_paralleltruss": "Exits before model construction without two MPI ranks. The pinned Tcl launcher is incompatible with the wheel's PMI1 client.",
    "doc_paralleltruss2": "Exits before model construction without two MPI ranks. The pinned Tcl launcher is incompatible with the wheel's PMI1 client.",
}

EXAMPLE_HEAVY = {
    "doc_dambreak": "PFEM remeshing and VTK output exceeded the 60-second default limit.",
    "doc_dambreak_bg": "PFEM remeshing and VTK output exceeded the 60-second default limit.",
    "doc_dambreak3d": "3D PFEM remeshing and VTK output exceeded the 60-second default limit.",
    "doc_elasticobstacle": "PFEM remeshing and VTK output exceeded the 60-second default limit.",
    "doc_obstacle_bg": "PFEM remeshing and VTK output exceeded the 60-second default limit.",
    "doc_pm4sand_cyc_cal": "188,000 calls plus over 10 MB of recorder data.",
    "doc_example_name_spaced_nonlinear_sdof": "749,000 calls over its parameter sweep.",
    "doc_freefieldeffective": "Effective-stress site response exceeded the 60-second default limit.",
    "doc_nonlinear_mdof": "35,001 steps and over 5 MB of recorder histories.",
    "doc_rcshearwall": "The native fiber wall analysis exceeded the 60-second default limit.",
}

# Keep the diagnostic specific so a different error breaks the test.
EXAMPLE_XFAIL = {
    "doc_beamthermal": (
        "call 58 (nodeDisp).return:",
        "First heated displacement differs, 0.0005634 versus 0.000560568844.",
    ),
    "doc_cantileversensitivity2d_v1": (
        "unsupported wide flange section geometry or counts",
        "The W-section fiber discretization is rejected. The sensitivity commands are also missing.",
    ),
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
    "doc_demo_portal_frame": (
        "unsupported in strut: printModel",
        "printModel is unsupported.",
    ),
    "doc_demo_quads_4x4": (
        "not associated with a value",
        "eleResponse('stress') returns an empty list and the quad postprocessor cannot construct nodal stresses.",
    ),
    "doc_elasticobstacle": (
        "recorder requires -file",
        "PVD recorder, PFEM analysis, mesh, and remesh are unsupported.",
    ),
    "doc_example1b": (
        "Data-1b/DFree.out mismatch at step 735",
        "A free-node horizontal displacement rounds to 0.00115310 in OpenSeesPy and 0.00115311 in Strut at step 735.",
    ),
    "doc_example3b": (
        "call 47 (analyze).return: expected 0, got -3",
        "The KrylovNewton retry after the first pushover failure also fails in Strut.",
    ),
    "doc_example_name_spaced_nonlinear_sdof": (
        "call 61179 (nodeVel).return:",
        "A velocity in the SDOF sweep diverges by 4.55e-7 at call 61,179.",
    ),
    "doc_freefieldeffective": (
        "recorder: expected an integer argument",
        "Element material recorders reject a quoted integration point such as '1'.",
    ),
    "doc_hello2": (
        "unsupported in strut: barrier",
        "barrier and Bcast are unsupported.",
    ),
    "doc_nonlinear_mdof": (
        "call 30 (analyze).return: expected 0, got -3",
        "The 35,001-step transient solve returns -3; OpenSeesPy completes.",
    ),
    "doc_obstacle_bg": (
        "recorder requires -file",
        "BgPVD recorder, PFEM analysis, mesh, and remesh are unsupported.",
    ),
    "doc_paralleltri31": (
        "unsupported in strut: start",
        "start, stop, setStartNodeTag, mesh, and numberer ParallelPlain are unsupported.",
    ),
    "doc_pile": (
        "call 1047 (nodeReaction).return[4]",
        "A near-zero node reaction differs by 2.04e-9, outside the existing tolerance.",
    ),
    "doc_pm4sand_cyc_cal": (
        "unsupported pattern Plain argument form",
        "Plain patterns with -factor or -fact are unsupported.",
    ),
    "doc_rcframeearthquake": (
        "unsupported mass after the session opened",
        "mass is rejected after the gravity stage opens the session.",
    ),
    "doc_rcshearwall": (
        "unsupported nDMaterial PlaneStressUserMaterial",
        "The PlaneStressUserMaterial factory is unsupported.",
    ),
    "doc_responsespectrumanalysisexample": (
        "unsupported in strut: modalProperties",
        "modalProperties and responseSpectrumAnalysis are unsupported.",
    ),
    "doc_steelframe2d": (
        "unsupported constraints after the session opened",
        "The pushover switches constraint handlers after the gravity solve.",
    ),
    "doc_steelframesensitivity2d_v1": (
        "unsupported parameter argument form",
        "The element section parameter form and sensitivity commands are unsupported.",
    ),
}


def default_examples():
    return sorted(examples().keys() - EXAMPLE_SKIP.keys() - EXAMPLE_HEAVY.keys())
