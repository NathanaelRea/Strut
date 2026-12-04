from importlib.metadata import version
import shutil
import subprocess
from pathlib import Path

import pytest

from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "tests/fixtures/opensees/OpenSeesSource/EXAMPLES/ExampleScripts"


def run_cli(*args, cwd=None):
    return subprocess.run(
        [find_solver(ROOT), *args], cwd=cwd, capture_output=True, text=True, timeout=20
    )


@pytest.mark.parametrize("flag", ["--help", "-h", "--version"])
def test_cli_information(flag):
    result = run_cli(flag)
    assert result.returncode == 0
    assert result.stderr == ""
    assert result.stdout.startswith("strut " if flag == "--version" else "Usage:")


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ([], "Usage:"),
        (["--output"], "--output requires a value"),
        (["--backend=other"], "--backend must be"),
        (["--unknown"], "unexpected argument"),
        (["missing.tcl"], "cannot open Tcl script: missing.tcl"),
    ],
)
def test_cli_input_errors(tmp_path, args, message):
    result = run_cli(*args, cwd=tmp_path)
    assert result.returncode == 2
    assert message in result.stderr
    assert "ABORT" not in result.stderr
    assert result.stdout == ""


@pytest.mark.parametrize(
    "args",
    [
        ("truss1.tcl",),
        ("--interactive-tcl", "truss1.tcl"),
        ("truss1.tcl", "--interactive-tcl"),
    ],
)
def test_cli_live_result(tmp_path, args):
    shutil.copy(EXAMPLES / "truss1.tcl", tmp_path)
    result = run_cli(*args, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    line = next(
        line for line in result.stdout.splitlines() if "Vertical Deflection is" in line
    )
    assert float(line.split()[-1]) == pytest.approx(0.703976270847434)
    assert (tmp_path / "truss1").is_dir()


@pytest.mark.parametrize(
    ("script", "message"),
    [
        ("Example4.1.tcl", "Pushover analysis completed SUCCESSFULLY"),
        ("Example1.1.tcl", None),
    ],
)
def test_cli_examples(tmp_path, script, message):
    shutil.copytree(EXAMPLES, tmp_path, dirs_exist_ok=True)
    result = run_cli(script, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    if message:
        assert message in result.stdout
    else:
        assert "type: Truss " in result.stderr
        assert "type: CorotTruss " in result.stderr


@pytest.mark.parametrize("mode", [("--interactive-tcl",), ("--input-tcl",)])
def test_cli_reports_unsupported_rcframe_load(tmp_path, mode):
    shutil.copy(EXAMPLES / "RCFrame1.tcl", tmp_path)
    result = run_cli(*mode, "RCFrame1.tcl", "--output", "out", cwd=tmp_path)
    assert result.returncode == 1
    assert "load -const in a Tcl pattern" in result.stderr


def test_python_cli_uses_distribution_version(monkeypatch, capsys):
    from strut._cli import main

    monkeypatch.setattr("sys.argv", ["strut", "--version"])
    main()
    assert capsys.readouterr().out == f"strut {version('strut-fea')}\n"


def test_cli_default_output_next_to_script(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    shutil.copy(EXAMPLES / "truss1.tcl", models)
    result = run_cli("models/truss1.tcl", "--interactive-tcl", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert (models / "truss1").is_dir()


def test_cli_rejects_invalid_input_cache(tmp_path):
    cache = tmp_path / "case.bin"
    cache.write_text("invalid cache\n")
    result = run_cli("--input-bin", cache, "--output", tmp_path / "out")
    assert result.returncode == 2
    assert result.stderr == "invalid native input cache magic\n"
