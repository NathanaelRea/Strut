import json

from strut import _hardware


def test_linux_profile_uses_affinity_and_cgroup_ancestors(monkeypatch, tmp_path):
    def write(filename, value):
        path = tmp_path / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value)

    monkeypatch.setattr(_hardware.sys, "platform", "linux")
    monkeypatch.setattr(_hardware.os, "sched_getaffinity", lambda _: {1, 2, 3, 4, 5})
    monkeypatch.setattr(_hardware, "_CPU", tmp_path / "cpu")
    monkeypatch.setattr(_hardware, "_NODE", tmp_path / "node")
    monkeypatch.setattr(_hardware, "_PROC", tmp_path / "proc")

    write("proc/self/cgroup", "0::/outer/inner\n")
    write(
        "proc/self/mountinfo",
        f"51 49 0:32 / {tmp_path / 'cgroup'} rw - cgroup2 cgroup2 rw\n",
    )
    write("cgroup/outer/inner/cpu.max", "max 100000")
    write("cgroup/outer/cpu.max", "250000 100000")
    write("cgroup/cpu.max", "800000 100000")
    write("cgroup/outer/inner/memory.max", "max")
    write("cgroup/outer/memory.max", "1000000")
    write("cgroup/memory.max", "5000000")
    write("proc/meminfo", "MemTotal:  80000 kB")
    write("proc/self/status", "Mems_allowed_list: 1\n")
    write("node/node0/cpulist", "0-3")
    write("node/node0/meminfo", "Node 0 MemTotal: 40000 kB")
    write("node/node1/cpulist", "4-7")
    write("node/node1/meminfo", "Node 1 MemTotal: 40000 kB")

    for cpu in range(1, 6):
        pair = f"{cpu & ~1}-{cpu | 1}"
        write(f"cpu/cpu{cpu}/topology/thread_siblings_list", pair)
        for level, size, shared in (
            (2, "512K" if cpu < 4 else "1024K", pair),
            (3, "16M" if cpu < 4 else "32M", "0-3" if cpu < 4 else "4-7"),
        ):
            index = f"cpu/cpu{cpu}/cache/index{level}"
            write(f"{index}/level", str(level))
            write(f"{index}/type", "Unified")
            write(f"{index}/size", size)
            write(f"{index}/shared_cpu_list", shared)

    profile = _hardware.hardware_profile()
    assert json.loads(json.dumps(profile)) == profile
    assert profile["logical_cpus"] == [1, 2, 3, 4, 5]
    assert profile["physical_cores"] == 3
    assert profile["cpu_quota"] == 2.5
    assert profile["workers"] == 2
    assert profile["memory_bytes"] == 80000 * 1024
    assert profile["memory_limit_bytes"] == 1000000
    assert profile["numa_nodes"] == [
        {
            "id": 0,
            "cpus": [1, 2, 3],
            "memory_allowed": False,
            "memory_bytes": 40000 * 1024,
        },
        {"id": 1, "cpus": [4, 5], "memory_allowed": True, "memory_bytes": 40000 * 1024},
    ]
    assert len(profile["cache_domains"]) == 5
    assert profile["cache_domains"][0]["cpus"] == [0, 1]
    assert profile["cache_domains"][0]["allowed_cpus"] == [1]
    assert _hardware.hardware_env() == {
        "STRUT_CPU_WORKERS": "2",
        "STRUT_L2_BYTES": str(512 * 1024),
        "STRUT_L3_BYTES": str(16 * 1024**2),
        "STRUT_ASSEMBLY_CACHE_BYTES": str(8 << 20),
    }

    (tmp_path / "cpu/cpu1/cache/index2/size").unlink()
    assert "STRUT_L2_BYTES" not in _hardware.hardware_env()


def test_cgroup_v1_reads_controller_mounts(monkeypatch, tmp_path):
    proc = tmp_path / "proc"
    (proc / "self").mkdir(parents=True)
    monkeypatch.setattr(_hardware, "_PROC", proc)
    (proc / "self/cgroup").write_text(
        "2:cpu,cpuacct:/container/job\n3:memory:/container/job\n"
    )
    lines = []
    for controller in ("cpu", "memory"):
        mount = tmp_path / f"{controller} mount"
        (mount / "job").mkdir(parents=True)
        escaped = str(mount).replace(" ", r"\040")
        lines.append(
            f"51 49 0:32 /container {escaped} rw - cgroup cgroup rw,{controller}"
        )
    (proc / "self/mountinfo").write_text("\n".join(lines))
    (tmp_path / "cpu mount/job/cpu.cfs_quota_us").write_text("50000")
    (tmp_path / "cpu mount/job/cpu.cfs_period_us").write_text("100000")
    (tmp_path / "memory mount/job/memory.limit_in_bytes").write_text(
        str((1 << 63) - 4096)
    )
    (tmp_path / "memory mount/memory.limit_in_bytes").write_text("2147483648")
    quota, memory = _hardware._cgroup_limits()
    assert quota == 0.5
    assert memory == 2147483648


def test_missing_linux_topology_keeps_affinity_worker_count(monkeypatch, tmp_path):
    monkeypatch.setattr(_hardware.sys, "platform", "linux")
    monkeypatch.setattr(_hardware.os, "sched_getaffinity", lambda _: {0, 3})
    for root in ("_PROC", "_CPU", "_NODE"):
        monkeypatch.setattr(_hardware, root, tmp_path)
    assert _hardware.hardware_env() == {"STRUT_CPU_WORKERS": "2"}
