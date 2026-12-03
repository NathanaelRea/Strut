import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import command_coverage


def test_tcl_dispatch_keeps_distinct_factories_and_detects_unbraced_commands(tmp_path):
    tcl, interpreter = (
        tmp_path / path for path in command_coverage.SOURCE_FILES["section"]
    )
    tcl.parent.mkdir(parents=True)
    interpreter.parent.mkdir(parents=True)
    tcl.write_text(
        """
        if (strcmp(argv[1], "A") == 0) { buildA(); }
        else if (strcmp(argv[1], "B") == 0) { buildB(); }
        else if (strcmp(argv[1], "B") == 0) { repeatB(); }
        else if (strcmp(argv[1], "C") == 0 || strcmp(argv[1], "c") == 0)
            return buildC();
        /* if (strcmp(argv[1], "Removed") == 0) { removed(); } */
        """
    )
    interpreter.write_text(
        'register(std::make_pair("A", &buildByDimension));\n'
        'register(std::make_pair("B", &buildByDimension));\n'
    )
    assert command_coverage.families(tmp_path, "section") == [["A"], ["B"], ["C", "c"]]


def test_release_diagnostics_exclude_unavailable_factories(monkeypatch):
    from subprocess import CompletedProcess

    def unavailable(command, **kwargs):
        message = Path(command[1]).read_text()
        diagnostics = {
            "section GenericND": "section GenericND is no longer available",
            "nDMaterial Damage2p": "SORRY - Damage2p source code not available in this version",
            "nDMaterial Bidirectional": (
                "nDMaterial Bidirectional is now a section model, please change to "
                "'section Bidirectional'"
            ),
        }
        diagnostic = next(value for key, value in diagnostics.items() if key in message)
        return CompletedProcess(command, 0, "RC=1\n", diagnostic + "\n")

    monkeypatch.setattr(command_coverage.subprocess, "run", unavailable)
    assert not command_coverage.opensees_accepts(
        Path("OpenSees"), "section", "GenericND"
    )
    assert not command_coverage.opensees_accepts(
        Path("OpenSees"), "nDMaterial", "Damage2p"
    )
    assert not command_coverage.opensees_accepts(
        Path("OpenSees"), "nDMaterial", "Bidirectional"
    )
    assert not command_coverage.opensees_accepts(
        Path("OpenSees"), "nDMaterial", "Faria1998"
    )
    assert not command_coverage.opensees_accepts(
        Path("OpenSees"), "nDMaterial", "Concrete"
    )
    assert not command_coverage.opensees_accepts(
        Path("OpenSees"), "nDMaterial", "MaterialCMM"
    )
    assert not command_coverage.opensees_accepts(
        Path("OpenSees"), "nDMaterial", "VonPapaDamage"
    )
    assert ("nDMaterial", "VonPapaDamage") in command_coverage.OPENSEESPY_FALLBACK_NAMES


def test_beam_column_dispatch_counts_distinct_formulations(tmp_path):
    tcl, _ = (tmp_path / path for path in command_coverage.SOURCE_FILES["element"])
    tcl.parent.mkdir(parents=True)
    tcl.write_text(
        'if (strcmp(argv[1],"forceBeamColumn") == 0 || strcmp(argv[1],"dispBeamColumn") == 0 || '
        'strcmp(argv[1],"forceBeamColumnCSBDI") == 0 || strcmp(argv[1],"nonlinearBeamColumn") == 0) '
        "{ TclModelBuilder_addForceBeamColumn(); }"
    )
    assert command_coverage.families(tmp_path, "element") == [
        ["forceBeamColumn", "nonlinearBeamColumn"],
        ["dispBeamColumn"],
        ["forceBeamColumnCSBDI"],
    ]


def test_secondary_tcl_factory_does_not_reassign_primary_alias(tmp_path):
    main = tmp_path / command_coverage.SOURCE_FILES["uniaxialMaterial"][0]
    drain, snap, _ = (
        tmp_path / p for p in command_coverage.TCL_DELEGATES["uniaxialMaterial"]
    )
    drain.parent.mkdir(parents=True)
    snap.parent.mkdir(parents=True)
    main.write_text(
        'if (strcmp(argv[1],"Hardening")==0 || strcmp(argv[1],"Hardening2")==0) { a(); }'
    )
    drain.write_text(
        'if (strcmp(argv[1],"Hardening2")==0 || strcmp(argv[1],"Hardening02")==0) { b(); }'
    )
    snap.write_text(
        'if (strcmp(argv[1],"Clough")==0 || strcmp(argv[1],"clough")==0 || strcmp(argv[1],"CloughHenry")==0) { c(); }'
    )
    groups = command_coverage.families(tmp_path, "uniaxialMaterial")
    assert groups == [
        ["Hardening", "Hardening2"],
        ["Hardening02"],
        ["CloughHenry"],
        ["Clough", "clough"],
    ]


def test_python_fallback_probes_new_registrations_and_rejects_unknown(monkeypatch):
    from subprocess import CompletedProcess

    def answer(argv, **kwargs):
        module, kind, name = argv[-3:]
        if name == "Withdrawn":
            diagnostic = "material temporarily removed"
        elif name == "Unknown" and module == "openseespy.opensees":
            diagnostic = "WARNING element type Unknown is unknown"
        elif name == "Unknown":
            diagnostic = "element: unsupported element type Unknown"
        else:
            diagnostic = "Invalid #args, want: element Pipe tag? nd1? nd2?"
        return CompletedProcess(argv, 0, "PROBE_FINISHED\n", diagnostic)

    monkeypatch.setattr(command_coverage.subprocess, "run", answer)
    for reference in (True, False):
        assert command_coverage.python_accepts("element", "Pipe", reference=reference)
        assert not command_coverage.python_accepts(
            "element", "Unknown", reference=reference
        )
    assert not command_coverage.python_accepts(
        "uniaxialMaterial", "Withdrawn", reference=True
    )
