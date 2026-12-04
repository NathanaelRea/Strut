import socket
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from scripts.centrifuge_recon.verify import opensees_executable
from scripts.solver_runner import find_solver

ROOT = Path(__file__).resolve().parents[2]


def _connect(port, udp, process):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and process.poll() is None:
        peer = socket.socket(type=socket.SOCK_DGRAM if udp else socket.SOCK_STREAM)
        try:
            peer.settimeout(0.15)
            peer.connect(("127.0.0.1", port))
            if udp:
                peer.send(b"a")
                assert peer.recv(1) == b"b"
            peer.settimeout(5)
            return peer
        except OSError:
            peer.close()
            time.sleep(0.01)
    if process.poll() is not None:
        output = process.communicate()[0]
        raise RuntimeError(f"actuator did not accept a connection: {output.decode()}")
    raise RuntimeError("actuator did not accept a connection")


def _recorder_directory(argv, directory):
    if "--output" in argv:
        output = Path(argv[argv.index("--output") + 1])
        return output / "__strut_domains" / "1"
    return directory


def _run(argv, kind, udp, directory):
    directory.mkdir()
    with socket.socket(type=socket.SOCK_DGRAM if udp else socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    script = directory / "actuator.tcl"
    definition = (
        "adapter 9 -node 2 -dof 1 -stif 40" if kind == "adapter" else f"{kind} 9 1 2 80"
    )
    class_tag = {"adapter": 89, "actuator": 88, "corotActuator": 87}[kind]
    responses = ["localForces", "daqForces", "basicDeformation", "daqDisplacements"]
    if kind == "adapter":
        responses.extend(["ctrlVelocities", "basicAccelerations"])
    script.write_text(f"""model basic -ndm 2 -ndf 2
node 1 0 0
node 2 2 0
fix 1 1 1
fix 2 0 1
element {definition} {port} {"-udp" if udp else ""}
if {{[lindex [getEleClassTags 9] 0] != {class_tag}}} {{error "actuator class"}}
uniaxialMaterial Elastic 1 40
element truss 2 1 2 1 1
timeSeries Linear 1
pattern Plain 1 1 {{load 2 3 0}}
constraints Plain
numberer Plain
system BandGeneral
algorithm Newton
integrator LoadControl 1
test NormDispIncr 1e-10 25
analysis Static
foreach response {{{" ".join(responses)}}} {{
    recorder Element -precision 16 -file [format "%s.out" $response] -ele 9 $response
}}
for {{set i 0}} {{$i < 4}} {{incr i}} {{
    if {{[analyze 1] != 0}} {{error "actuator solve"}}
    set responses [list]
    foreach response {{{" ".join(responses)}}} {{
        lappend responses {{*}}[eleResponse 9 $response]
    }}
    puts "ROW [getTime] [nodeDisp 2 1] [eleForce 9] $responses"
    if {{"{kind}" eq "adapter"}} {{puts "KIN [nodeVel 2 1] [nodeAccel 2 1]"}}
}}
wipe
""")
    with subprocess.Popen(
        [*argv, str(script)],
        cwd=directory,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    ) as process:
        try:
            feedback = []
            with _connect(port, udp, process) as peer:
                control_kinematics = int(kind == "adapter")
                peer.sendall(
                    struct.pack(
                        "=11i",
                        1,
                        control_kinematics,
                        control_kinematics,
                        0,
                        0,
                        1,
                        0,
                        0,
                        1,
                        0,
                        4,
                    )
                )
                for step, control in enumerate((0.01, -0.03, 0.08, 0.0)):
                    if step:
                        peer.sendall(struct.pack("=4d", 10, 0, 0, 0))
                        frame = bytearray()
                        while len(frame) < 32:
                            chunk = peer.recv(32 - len(frame))
                            assert chunk, "actuator closed the connection during DAQ"
                            frame.extend(chunk)
                        feedback.append(struct.unpack("=4d", frame))
                    peer.sendall(
                        struct.pack(
                            "=4d",
                            3,
                            control,
                            0.3 + step if control_kinematics else 0,
                            -0.7 - step if control_kinematics else 0,
                        )
                    )
                output = process.communicate(timeout=10)[0]
                assert process.returncode == 0, output.decode()
        finally:
            if process.poll() is None:
                process.kill()
    rows = [
        line.split()[1:] for line in output.splitlines() if line.startswith(b"ROW ")
    ]
    assert len(rows) == 4, output.decode()
    output_dir = _recorder_directory(argv, directory)
    records = [np.loadtxt(output_dir / f"{name}.out", ndmin=2) for name in responses]
    if kind == "adapter":
        kinematics = [
            line.split()[1:] for line in output.splitlines() if line.startswith(b"KIN ")
        ]
        np.testing.assert_allclose(
            np.asarray(kinematics, dtype=float), [[0.3 + i, -0.7 - i] for i in range(4)]
        )
    return feedback, np.asarray(rows, dtype=float), *records


@pytest.mark.parametrize("kind", ["actuator", "corotActuator", "adapter"])
@pytest.mark.parametrize("udp", [False, True], ids=["tcp", "udp"])
def test_remote_actuator_control_and_feedback(kind, udp, tmp_path):
    reference = opensees_executable()
    if not reference.is_file():
        pytest.skip("Pinned OpenSees is unavailable")
    expected = _run([reference], kind, udp, tmp_path / "pinned")
    actual = _run(
        [
            find_solver(ROOT),
            "--output",
            tmp_path / "result",
            "--replay-mode",
            "live",
            "--interactive-tcl",
        ],
        kind,
        udp,
        tmp_path / "native",
    )
    for result, oracle in zip(actual, expected, strict=True):
        np.testing.assert_allclose(result, oracle, atol=1e-10, rtol=1e-10)


def _read_frame(peer, count):
    frame = bytearray()
    while len(frame) < count:
        chunk = peer.recv(count - len(frame))
        assert chunk, "remote element connection closed unexpectedly"
        frame.extend(chunk)
    return frame


def _client(argv, directory, transient=False):
    directory.mkdir()
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(10)
        port = listener.getsockname()[1]
        script = directory / "client.tcl"
        integrator = "Newmark 0.5 0.25" if transient else "LoadControl 1"
        analysis = "Transient" if transient else "Static"
        step_args = "1 0.1" if transient else "1"
        responses = [
            "localForces",
            "daqForces",
            "ctrlDisplacements",
            "ctrlVelocities",
            "ctrlAccelerations",
        ]
        script.write_text(f"""model basic -ndm 2 -ndf 2
node 2 2 0
element genericClient 9 -node 2 -dof 1 2 -server {port} 127.0.0.1 -dataSize 12
if {{[lindex [getEleClassTags 9] 0] != 110}} {{error "generic client class"}}
timeSeries Linear 1
pattern Plain 1 1 {{load 2 3 1}}
constraints Plain
numberer Plain
system BandGeneral
algorithm Newton
test NormDispIncr 1e-11 15
integrator {integrator}
analysis {analysis}
foreach response {{{" ".join(responses)}}} {{
    recorder Element -precision 16 -file [format "%s.out" $response] -ele 9 $response
}}
for {{set i 0}} {{$i < 4}} {{incr i}} {{
    if {{[analyze {step_args}] != 0}} {{error "client analyze failed"}}
    set responses [list]
    foreach response {{{" ".join(responses)}}} {{
        lappend responses {{*}}[eleResponse 9 $response]
    }}
    puts "ROW [nodeDisp 2] [eleForce 9] $responses"
}}
wipe
""")
        with subprocess.Popen(
            [*argv, script],
            cwd=directory,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        ) as process:
            try:
                peer, _ = listener.accept()
                with peer:
                    peer.settimeout(5)
                    assert struct.unpack("=11i", _read_frame(peer, 44)) == (
                        2,
                        2,
                        2,
                        0,
                        1,
                        0,
                        0,
                        0,
                        2,
                        0,
                        12,
                    )
                    codec = struct.Struct("=12d")
                    commits = 0
                    disp = (0.0, 0.0)
                    max_accel = 0.0
                    while True:
                        request = codec.unpack(_read_frame(peer, codec.size))
                        action = int(request[0])
                        if action == 99:
                            break
                        if action == 3:
                            disp = request[1:3]
                            max_accel = max(max_accel, abs(request[5]), abs(request[6]))
                        elif action == 5:
                            commits += 1
                        else:
                            values = [0.0] * 12
                            if action in (12, 13):
                                values[:4] = [80.0, 10.0, 10.0, 32.0]
                            elif action == 10:
                                values[:2] = [
                                    80 * disp[0] + 10 * disp[1],
                                    10 * disp[0] + 32 * disp[1],
                                ]
                            else:
                                assert action in (14, 15)
                                if transient:
                                    values[:4] = (
                                        [0.3, 0.1, 0.1, 0.5]
                                        if action == 14
                                        else [2.0, 0.2, 0.2, 1.0]
                                    )
                            peer.sendall(codec.pack(*values))
                    if transient:
                        assert max_accel > 0.01
                    assert commits == 4
                    output = process.communicate(timeout=5)[0]
                    assert process.returncode == 0, output
            finally:
                if process.poll() is None:
                    process.kill()
    rows = [
        line.split()[1:] for line in output.splitlines() if line.startswith(b"ROW ")
    ]
    assert len(rows) == 4
    output_dir = _recorder_directory(argv, directory)
    records = [np.loadtxt(output_dir / f"{name}.out", ndmin=2) for name in responses]
    return np.asarray(rows, dtype=float), *records


@pytest.mark.parametrize("transient", [False, True], ids=["static", "transient"])
def test_generic_client_remote_coupled_tangent(tmp_path, transient):
    reference = opensees_executable()
    if not reference.is_file():
        pytest.skip("Pinned OpenSees is unavailable")
    actual = _client(
        [
            find_solver(ROOT),
            "--output",
            tmp_path / "result",
            "--replay-mode",
            "live",
            "--interactive-tcl",
        ],
        tmp_path / "native",
        transient,
    )
    expected = _client([reference], tmp_path / "pinned", transient)
    for result, oracle in zip(actual, expected, strict=True):
        np.testing.assert_allclose(result, oracle, rtol=1e-10, atol=1e-10)
