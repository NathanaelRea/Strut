import subprocess
from pathlib import Path

import pytest

from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl", "python"])
def test_recorder_file_conversions(tmp_path, mode):
    import openseespy.opensees as pinned

    source = tmp_path / "rows.txt"
    # The last-byte read affects how the reference infers column count.
    # Exercise regular files, a short file that triggers it, and an empty file.
    for text in [
        "3.25 -2.5\n0.12345678901234567 1e+16\n5e-6 -6e6\n",
        "1 2 3 4\n",
        "",
    ]:
        source.write_text(text)
        expected_binary = tmp_path / "reference.bin"
        expected_text = tmp_path / "reference.txt"
        pinned.convertTextToBinary(str(source), str(expected_binary))
        pinned.convertBinaryToText(str(expected_binary), str(expected_text))
        binary = tmp_path / "actual.bin"
        converted = tmp_path / "actual.txt"
        if mode == "python":
            import strut.opensees as ops

            ops.convertTextToBinary(str(source), str(binary))
            ops.convertBinaryToText(str(binary), str(converted))
        else:
            script = tmp_path / "convert.tcl"
            script.write_text(
                f"convertTextToBinary {{{source}}} {{{binary}}}\n"
                f"convertBinaryToText {{{binary}}} {{{converted}}}\n"
            )
            subprocess.run(
                [find_solver(ROOT), mode, script, "--output", tmp_path / "out"],
                check=True,
            )
        assert binary.read_bytes() == expected_binary.read_bytes()
        assert converted.read_text() == expected_text.read_text()


@pytest.mark.parametrize("mode", ["--input-tcl", "--interactive-tcl", "python"])
def test_strip_xml_recorder_outputs(tmp_path, mode):
    src = tmp_path / "recorder.xml"
    src.write_text("<OpenSees>\n<Data>\n1 2\n3 4\n</Data>\n</OpenSees>\n")
    data = tmp_path / "output.dat"
    desc = tmp_path / "description.xml"
    for optional in (False, True):
        data.write_text("previous data")
        desc.write_text("previous description")
        paths = [src, data] + ([desc] if optional else [])
        if mode == "python":
            import strut.opensees as ops

            ops.stripXML(*(str(p) for p in paths))
        else:
            script = tmp_path / "strip.tcl"
            script.write_text(
                "stripXML " + " ".join("{" + str(p) + "}" for p in paths) + "\n"
            )
            subprocess.run(
                [find_solver(ROOT), mode, script, "--output", tmp_path / "out"],
                check=True,
            )
        assert data.read_bytes() == b""
        assert desc.read_bytes() == (b"" if optional else b"previous description")
