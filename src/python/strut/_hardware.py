"""Detect the CPU and memory topology visible to a Strut process."""

import os
import re
import sys
from fractions import Fraction
from pathlib import Path, PurePosixPath

_PROC = Path("/proc")
_CPU = Path("/sys/devices/system/cpu")
_NODE = Path("/sys/devices/system/node")


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return ""


def _cpulist(value: str) -> set[int]:
    cpus = set()
    for part in value.split(","):
        match = re.fullmatch(r"([0-9]+)(?:-([0-9]+))?", part)
        if match:
            start = int(match[1])
            end = int(match[2] or match[1])
            cpus.update(range(start, end + 1))
    return cpus


def _size(value: str) -> int | None:
    match = re.fullmatch(r"([0-9]+)\s*([KMG]?)B?", value, re.IGNORECASE)
    if match:
        return int(match[1]) << (10 * " KMG".index(match[2].upper() or " "))
    return None


def _mount_path(value: str) -> str:
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), value)


def _cgroup_directories():
    """Yield the visible directory and ancestors for each active controller."""
    memberships = {}
    for line in _read(_PROC / "self/cgroup").splitlines():
        fields = line.split(":", 2)
        if len(fields) == 3:
            for controller in fields[1].split(","):
                memberships[controller] = PurePosixPath(fields[2])

    for line in _read(_PROC / "self/mountinfo").splitlines():
        mount, separator, filesystem = line.partition(" - ")
        if not separator:
            continue
        fields = mount.split()
        fs = filesystem.split()
        if len(fields) < 5 or len(fs) < 3 or fs[0] not in {"cgroup", "cgroup2"}:
            continue
        root = PurePosixPath(_mount_path(fields[3]))
        point = Path(_mount_path(fields[4]))
        controllers = {""} if fs[0] == "cgroup2" else set(fs[2].split(","))
        for controller in controllers & memberships.keys() & {"", "cpu", "memory"}:
            member = memberships[controller]
            if not member.is_absolute() or ".." in member.parts:
                continue
            if member.is_relative_to(root):
                relative = member.relative_to(root)
            else:
                # A cgroup namespace may report a path relative to its own root.
                relative = member.relative_to("/")
            parts = relative.parts
            for depth in range(len(parts), -1, -1):
                yield controller, point.joinpath(*parts[:depth])


def _cgroup_limits() -> tuple[Fraction | None, int | None]:
    quotas = []
    memories = []
    for controller, path in _cgroup_directories():
        try:
            if controller == "":
                cpu = _read(path / "cpu.max").split()
                quota, period = (
                    map(int, cpu) if len(cpu) == 2 and cpu[0] != "max" else (0, 0)
                )
            elif controller == "cpu":
                quota = int(_read(path / "cpu.cfs_quota_us"))
                period = int(_read(path / "cpu.cfs_period_us"))
            else:
                quota, period = 0, 0
            if quota > 0 and period > 0:
                quotas.append(Fraction(quota, period))
        except ValueError:
            pass
        if controller in {"", "memory"}:
            filename = "memory.max" if controller == "" else "memory.limit_in_bytes"
            limit = _size(_read(path / filename))
            # v1 represents an unlimited value as LONG_MAX rounded to a page.
            if limit is not None and (controller == "" or limit < 1 << 60):
                memories.append(limit)
    return min(quotas, default=None), min(memories, default=None)


def _logical_cpus() -> set[int]:
    try:
        cpus = os.sched_getaffinity(0)
        if cpus:
            return cpus
    except (AttributeError, OSError):
        pass
    online = _cpulist(_read(_CPU / "online")) if sys.platform == "linux" else set()
    return online or set(range(os.cpu_count() or 1))


def _cpu_topology(cpus: set[int]) -> tuple[int | None, list[dict]]:
    cores = set()
    caches = {}
    for cpu in sorted(cpus):
        path = _CPU / f"cpu{cpu}"
        siblings = _cpulist(_read(path / "topology/thread_siblings_list"))
        if cpu in siblings:
            cores.add(tuple(sorted(siblings & cpus)))
        for index in (path / "cache").glob("index*"):
            level = _read(index / "level")
            kind = _read(index / "type")
            if level not in {"1", "2", "3"} or kind not in {"Data", "Unified"}:
                continue
            shared = _cpulist(_read(index / "shared_cpu_list"))
            size = _size(_read(index / "size"))
            if cpu in shared and size:
                key = int(level), kind, tuple(sorted(shared))
                caches[key] = min(size, caches.get(key, size))
    domains = [
        {
            "level": level,
            "type": kind,
            "cpus": list(shared),
            "allowed_cpus": sorted(cpus.intersection(shared)),
            "bytes": size,
        }
        for (level, kind, shared), size in sorted(caches.items())
    ]
    covered = set().union(*cores)
    return (len(cores) if covered == cpus else None), domains


def _memory_total(value: str) -> int | None:
    match = re.search(r"\bMemTotal:\s*([0-9]+\s+kB)", value)
    return _size(match[1]) if match else None


def _numa_nodes(cpus: set[int]) -> list[dict]:
    status = _read(_PROC / "self/status")
    match = re.search(r"^Mems_allowed_list:\s*([0-9,-]+)", status, re.MULTILINE)
    allowed = _cpulist(match[1]) if match else None
    nodes = []
    for path in _NODE.glob("node[0-9]*"):
        node = int(path.name.removeprefix("node"))
        local = sorted(cpus & _cpulist(_read(path / "cpulist")))
        if local or allowed is None or node in allowed:
            nodes.append(
                {
                    "id": node,
                    "cpus": local,
                    "memory_allowed": allowed is None or node in allowed,
                    "memory_bytes": _memory_total(_read(path / "meminfo")),
                }
            )
    return sorted(nodes, key=lambda node: node["id"])


def hardware_profile() -> dict:
    """Return process-visible topology and suggested worker and cache defaults."""
    cpus = _logical_cpus()
    cores, domains = None, []
    quota, memory_limit = None, None
    memory, nodes, models = None, [], []
    if sys.platform == "linux":
        cores, domains = _cpu_topology(cpus)
        quota, memory_limit = _cgroup_limits()
        memory = _memory_total(_read(_PROC / "meminfo"))
        nodes = _numa_nodes(cpus)
        models = sorted(
            set(
                re.findall(
                    r"^model name[ \t]*:[ \t]*(.+)$",
                    _read(_PROC / "cpuinfo"),
                    re.MULTILINE,
                )
            )
        )
    workers = cores or len(cpus)
    if quota is not None:
        workers = min(workers, max(1, int(quota)))

    def cache_bytes(level: int) -> int | None:
        matching = [domain for domain in domains if domain["level"] == level]
        if set().union(*(domain["allowed_cpus"] for domain in matching)) == cpus:
            return min(domain["bytes"] for domain in matching)
        return None

    return {
        "cpu_models": models,
        "logical_cpus": sorted(cpus),
        "physical_cores": cores,
        "cpu_quota": float(quota) if quota is not None else None,
        "workers": workers,
        "l1_bytes": cache_bytes(1),
        "l2_bytes": cache_bytes(2),
        "l3_bytes": cache_bytes(3),
        "cache_domains": domains,
        "numa_nodes": nodes,
        "memory_bytes": memory,
        "memory_limit_bytes": memory_limit,
    }


def hardware_env(profile: dict | None = None) -> dict[str, str]:
    """Return detected defaults for the native solver's environment."""
    if profile is None:
        profile = hardware_profile()
    names = {
        "STRUT_CPU_WORKERS": "workers",
        "STRUT_L2_BYTES": "l2_bytes",
        "STRUT_L3_BYTES": "l3_bytes",
    }
    settings = {
        variable: str(profile[key])
        for variable, key in names.items()
        if profile[key] is not None
    }
    # Two result batches can be live while one is scattered. Reserve
    # half the smallest shared cache for model state and matrix data.
    if profile["l3_bytes"]:
        settings["STRUT_ASSEMBLY_CACHE_BYTES"] = str(
            min(1 << 30, max(1, profile["l3_bytes"] // 2))
        )
    return settings
