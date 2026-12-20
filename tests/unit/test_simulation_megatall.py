from copy import deepcopy
from pathlib import Path


def test_seeded_megatall_preserves_source_and_nonframe_materials(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from simulation import megatall
    from simulation.excitation import motion

    original_motion = tmp_path / "original.dat"
    original_motion.write_text("0 0.1 0.2 0.3\n")
    source = {
        "model": {"ndm": 3, "ndf": 6},
        "nodes": [{"id": 1, "z": 0.0}, {"id": 2, "z": 6.0}],
        "elements": [
            {"type": "dispBeamColumn3d", "nodes": [1, 2], "section": 1},
            {"type": "truss", "nodes": [1, 2], "material": 3},
            {"type": "shell", "nodes": [1, 2], "section": 2},
        ],
        "sections": [
            {
                "id": 1,
                "type": "FiberSection3d",
                "params": {
                    "fibers": [{"material": 1}, {"material": 2}, {"material": 3}]
                },
            },
            {
                "id": 2,
                "type": "LayeredShellSection",
                "params": {"layers": [{"material": 4}]},
            },
        ],
        "materials": [
            {
                "id": 1,
                "type": "Concrete01",
                "params": {
                    "fpc": -60e6,
                    "epsc0": -0.002,
                    "fpcu": -30e6,
                    "epscu": -0.004,
                },
            },
            {
                "id": 2,
                "type": "Steel02",
                "params": {"Fy": 400e6, "E0": 2e11, "b": 0.001},
            },
            {
                "id": 3,
                "type": "Steel02",
                "params": {"Fy": 400e6, "E0": 2e11, "b": 0.001},
            },
            {"id": 4, "type": "ConcreteS", "params": {}},
        ],
        "masses": [{"node": 2, "dof": 1, "value": 5000.0}],
        "time_series": [
            {"tag": 1, "type": "Linear", "factor": 1.0},
            {"tag": 2, "type": "Path", "dt": 0.01, "values_path": str(original_motion)},
        ],
        "analysis": {
            "stages": [
                {
                    "pattern": {"type": "Plain", "tag": 1, "time_series": 1},
                    "loads": [{"node": 2, "dof": 3, "value": -49033.25}],
                },
                {
                    "pattern": {
                        "type": "UniformExcitation",
                        "direction": 1,
                        "accel": 2,
                    },
                    "analysis": {"dt": 0.02, "integrator": {"type": "Newmark"}},
                    "rayleigh": {"alphaM": 0.05},
                },
            ]
        },
    }
    snapshot = deepcopy(source)
    monkeypatch.setattr(megatall, "_source", lambda: source)
    build_slice = megatall.build_slice

    def build_excerpt(*args, **kwargs):
        return build_slice(*args, accel_start=0.0, **kwargs)

    monkeypatch.setattr(megatall, "build_slice", build_excerpt)
    frame_types = set()
    for seed in range(10):
        case = megatall.generate(seed, "small", 20)
        assert case == megatall.generate(seed, "small", 20)
        assert case["materials"][2:] == snapshot["materials"][2:]
        assert case["sections"] == snapshot["sections"]
        frame_types.update(material["type"] for material in case["materials"][:2])
        assert case["time_series"][-1]["values"] == motion(seed, 20)
        assert case["time_series"][-1]["factor"] == 1.0
        assert case["analysis"]["stages"][-1]["analysis"]["dt"] == 0.01
        assert case["analysis"]["stages"][-1]["analysis"]["steps"] == 20
        assert all(
            recorder["type"] == "node_displacement" for recorder in case["recorders"]
        )

    assert frame_types == {"Concrete01", "Concrete02", "Steel01", "Steel02"}
    assert source == snapshot
