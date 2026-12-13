"""MPI dispatch for rank-local and partitioned truss models."""

import os


def connect(call):
    # Keep serial imports independent of the optional MPI installation.
    size = max(
        int(os.environ.get(name, "1"))
        for name in (
            "PMI_SIZE",
            "PMIX_SIZE",
            "OMPI_COMM_WORLD_SIZE",
            "MV2_COMM_WORLD_SIZE",
        )
    )
    if size < 2:
        return None
    try:
        from mpi4py import MPI
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError(
            "Strut MPI requires the strut-fea[mpi] extra and a compatible MPI library"
        ) from exc
    if MPI.COMM_WORLD.Get_size() != size:
        raise RuntimeError("Strut could not join the launched MPI world")
    return ParallelTruss(MPI.COMM_WORLD, call)


_ANALYSIS_COMMANDS = (
    "constraints",
    "numberer",
    "test",
    "algorithm",
    "system",
    "integrator",
    "analysis",
)
_DEFINITIONS = ("node", "uniaxialMaterial", "fix", "element", "timeSeries")
_MODEL_COMMANDS = {"model", "mass", "pattern", "load", *_DEFINITIONS}
_NODE_QUERIES = {"nodeCoord", "nodeDisp", "nodeVel", "nodeAccel"}
_RANK_LOCAL_SYSTEMS = {("UmfPack",), ("Umfpack",)}


def _merge_patterns(target, source):
    for tag, (args, loads) in source.items():
        merged_args, merged_loads = target.setdefault(tag, (args, []))
        if merged_args != args:
            raise ValueError(f"conflicting MPI pattern tag {tag}")
        merged_loads.extend(loads)


class ParallelTruss:
    def __init__(self, comm, call):
        self.comm = comm
        self.call = call
        self.rank = comm.Get_rank()
        self.size = comm.Get_size()
        self.reset()

    def reset(self):
        self.model = None
        self.definitions = {name: {} for name in _DEFINITIONS}
        self.masses = {}
        self.patterns = {}
        self.current_pattern = None
        self.settings = {}
        self.assembled = False
        self.pending_patterns = {}

    def dispatch(self, name, args):
        if name == "wipe":
            result = self.call(name, args)
            self.reset()
            return result
        if name == "analyze":
            return self.analyze(args)
        if name in _NODE_QUERIES:
            if args and args[0] not in self.definitions["node"]:
                raise ValueError(f"node {args[0]} is absent on rank {self.rank}")
            return self.call(name, args)
        if name in {"start", "stop", "getTime"}:
            return self.call(name, args)
        if name == "element" and args and args[0].strip().lower() != "truss":
            raise ValueError("MPI assembly supports Truss elements")
        if name == "pattern" and args and args[0].strip() != "Plain":
            raise ValueError("MPI assembly supports Plain load patterns")
        if self.assembled and self.settings.get("system") == ("Mumps",):
            return self._dispatch_static_update(name, args)
        if self.assembled or name not in _MODEL_COMMANDS | set(_ANALYSIS_COMMANDS):
            raise ValueError(f"{name} is unavailable for this MPI truss model")
        result = self.call(name, args)
        if name == "model":
            self.model = args
        elif name in _DEFINITIONS:
            tag = (
                args[1]
                if name in {"uniaxialMaterial", "element", "timeSeries"}
                else args[0]
            )
            if name == "node":
                args = self._node_without_mass(tag, args)
            self.definitions[name][tag] = args
        elif name == "mass":
            self.masses[args[0]] = tuple(self.call("nodeMass", args[:1]))
        elif name == "pattern":
            self.current_pattern = args[1]
            self.patterns[self.current_pattern] = (args, [])
        elif name == "load":
            self.patterns[self.current_pattern][1].append(args)
        else:
            self.settings[name] = args
        return result

    def _node_without_mass(self, tag, args):
        # The native command has already validated options and numeric values.
        kept = []
        inline_mass = False
        for arg in args:
            if isinstance(arg, str):
                inline_mass = arg.strip() in {"-mass", "-Mass"}
            if not inline_mass:
                kept.append(arg)
        if len(kept) != len(args):
            self.masses[tag] = tuple(self.call("nodeMass", (tag,)))
        return tuple(kept)

    def analyze(self, args):
        # UmfPack assembles each rank's own domain, even with ParallelPlain.
        if self.settings.get("system") in _RANK_LOCAL_SYSTEMS:
            return self.call("analyze", args)

        local = None
        if not self.assembled:
            local = (
                self.model,
                self.definitions,
                self.masses,
                self.patterns,
                self.settings,
            )
        partitions = self.comm.allgather(
            (args, local, self.settings, self.pending_patterns)
        )
        if any(step != args for step, _, _, _ in partitions):
            raise ValueError("MPI ranks must call analyze with the same step arguments")
        if any((domain is None) != self.assembled for _, domain, _, _ in partitions):
            raise ValueError("MPI ranks must rebuild the domain together after wipe")
        if any(settings != self.settings for _, _, settings, _ in partitions):
            raise ValueError("MPI ranks must select the same analysis commands")
        if not self.assembled:
            self.assemble([domain for _, domain, _, _ in partitions])
            self.assembled = True
            self.current_pattern = None
        elif self.settings.get("system") == ("Mumps",):
            patterns = {}
            for _, _, _, pending_patterns in partitions:
                _merge_patterns(patterns, pending_patterns)
            self._apply_patterns(patterns)
            self.pending_patterns.clear()
            self.current_pattern = None
        return self.call("analyze", args)

    def _dispatch_static_update(self, name, args):
        if name == "pattern":
            if len(args) < 3:
                raise ValueError("Plain pattern expects a tag and time series")
            tag = args[1]
            if tag in self.pending_patterns:
                raise ValueError(f"duplicate MPI pattern tag {tag}")
            self.current_pattern = tag
            self.pending_patterns[tag] = (args, [])
            return None
        if name == "load":
            if self.current_pattern is None:
                raise ValueError("MPI load requires a new Plain pattern")
            self.pending_patterns[self.current_pattern][1].append(args)
            return None
        if name in {"loadConst", "domainChange", "integrator"}:
            if name == "loadConst" and self.pending_patterns:
                raise ValueError(
                    "MPI loadConst requires the new patterns to be analyzed"
                )
            result = self.call(name, args)
            if name == "integrator":
                self.settings[name] = args
            return result
        raise ValueError(f"{name} is unavailable for this MPI truss model")

    def _apply_patterns(self, patterns):
        for args, loads in patterns.values():
            self.call("pattern", args)
            for load in loads:
                self.call("load", load)

    def assemble(self, domains):
        model, _, _, _, settings = domains[0]
        if model is None or any(d[0] != model or d[4] != settings for d in domains):
            raise ValueError(
                "MPI ranks must select the same model and analysis commands"
            )
        if settings.get("system") == ("Mumps",):
            required = {
                "constraints": ("Transformation",),
                "numberer": ("ParallelPlain",),
                "algorithm": ("Newton",),
                "analysis": ("Static",),
            }
            if settings.get("integrator", ())[:1] != ("LoadControl",) or any(
                settings.get(name) != args for name, args in required.items()
            ):
                raise ValueError(
                    "MPI Mumps truss assembly requires Transformation, ParallelPlain, "
                    "Newton, LoadControl, and Static"
                )
        else:
            required = {
                "constraints": ("Transformation",),
                "numberer": ("ParallelPlain",),
                "algorithm": ("Linear",),
                "system": ("MPIDiagonal",),
                "integrator": ("ExplicitDifference",),
                "analysis": ("Transient",),
            }
            if any(settings.get(name) != args for name, args in required.items()):
                raise ValueError(
                    "MPI truss assembly requires Transformation, ParallelPlain, Linear, "
                    "MPIDiagonal, ExplicitDifference, and Transient"
                )

        definitions = {name: {} for name in _DEFINITIONS}
        shared_fixities = {}
        masses = {}
        patterns = {}
        for _, rank_defs, rank_masses, rank_patterns, _ in domains:
            for tag in rank_defs["node"]:
                fixity = rank_defs["fix"].get(tag)
                if shared_fixities.setdefault(tag, fixity) != fixity:
                    raise ValueError(f"conflicting MPI fixity for node {tag}")
            for name, tagged in rank_defs.items():
                for tag, args in tagged.items():
                    merged = definitions[name]
                    if tag in merged and (name == "element" or merged[tag] != args):
                        raise ValueError(f"conflicting MPI {name} tag {tag}")
                    merged[tag] = args
            for node, mass in rank_masses.items():
                previous = masses.get(node, (0.0,) * len(mass))
                masses[node] = tuple(a + b for a, b in zip(previous, mass, strict=True))
            _merge_patterns(patterns, rank_patterns)

        self.call("wipe", ())
        self.call("model", model)
        for name, tagged in definitions.items():
            for tag, args in tagged.items():
                if name == "node" and tag in masses:
                    args = (*args, "-mass", *masses[tag])
                self.call(name, args)
        self._apply_patterns(patterns)
        for name in _ANALYSIS_COMMANDS:
            if name in settings:
                self.call(name, settings[name])
