"""A suite resolves to concrete, independently replayable scenarios."""

from dataclasses import dataclass

from .controls import CONTROLS, ELEMENTS, model
from .domains import DOMAINS as FRAME_DOMAINS
from .seed import derive, stream

DOMAINS = (*FRAME_DOMAINS, "megatall")
SUITES = (
    "controls",
    "history",
    "smoke",
    "reference",
    "pr",
    "boundary",
    "explore",
    "regression",
    "large",
    "nightly",
)
# Explicit IDs stay put when a new domain joins the registry.
REFERENCE = {
    "rc-frame": 101,
    "steel-frame": 102,
    "mixed": 103,
    "elastic-frame": 104,
    "braced-frame": 105,
    "hinges": 106,
    "shell": 107,
    "megatall": 108,
    "tower": 109,
}


@dataclass(frozen=True)
class Scenario:
    seed: int
    domain: str
    size: str = "small"
    warmup: int = 10
    steps: int = 40
    group: str = "single"
    control: str = ""

    @property
    def name(self) -> str:
        return f"{self.group}_{self.control or self.domain}_{self.seed}"

    @property
    def reproduce(self) -> str:
        boundary = " --boundary" if self.group == "boundary" else ""
        if self.control:
            boundary = f" --control {self.control}"
        return (
            f"uv run scripts/simulate.py --seed {self.seed} --domain {self.domain} "
            f"--size {self.size} --warmup {self.warmup} --steps {self.steps}{boundary}"
        )

    def generate(self) -> dict:
        if self.control:
            return model(self.control, self.seed, self.size, self.warmup + self.steps)
        if self.domain == "megatall":
            from .megatall import generate as slice_model

            return slice_model(self.seed, self.size, self.warmup + self.steps)
        from .domains import generate

        return generate(
            self.domain,
            self.seed,
            self.size,
            self.warmup + self.steps,
            boundary=self.group == "boundary",
        )

    def coverage(self, data: dict) -> dict:
        result = {}
        for key in ("materials", "elements", "sections", "nd_materials"):
            result[key] = sorted(
                {item["type"] for item in data.get(key, []) if "type" in item}
            )
        analysis = data["analysis"]
        if analysis.get("stages"):
            analysis = analysis["stages"][-1]["analysis"]
        result.update(
            nodes=len(data["nodes"]),
            element_count=len(data["elements"]),
            system=analysis.get("system"),
            algorithm=analysis.get("algorithm"),
            constraints=analysis.get("constraints"),
            integration=sorted(
                {e["integration"] for e in data["elements"] if "integration" in e}
            ),
            transformations=sorted(
                {
                    e["geomTransf"]
                    for e in data["elements"]
                    if isinstance(e.get("geomTransf"), str)
                }
            ),
            fiber_counts=[
                len(params.get("fibers", []))
                + sum(
                    p["num_subdiv_y"] * p["num_subdiv_z"]
                    for p in params.get("patches", [])
                )
                + sum(layer["num_bars"] for layer in params.get("layers", []))
                for section in data["sections"]
                if section["type"].startswith("FiberSection")
                for params in [section["params"]]
            ],
        )
        return result


# Add minimized reproductions here with their original domain and settings.
REGRESSIONS: tuple[Scenario, ...] = ()


def single(seed: int, domain: str | None = None) -> Scenario:
    return Scenario(seed, domain or stream(seed, "domain").choice(DOMAINS))


def select(suite: str, seed: int) -> list[Scenario]:
    if suite == "controls":
        return [
            Scenario(
                101,
                c if c in ELEMENTS else "rc-frame",
                "medium",
                group="control",
                control=c,
            )
            for c in CONTROLS
        ]
    if suite == "history":
        return (
            select("pr", seed)
            + select("controls", seed)
            + [
                Scenario(
                    104,
                    c if c in ELEMENTS else "rc-frame",
                    "medium",
                    steps=100,
                    group="control",
                    control=c,
                )
                for c in CONTROLS
            ]
        )
    if suite == "regression":
        return list(REGRESSIONS)
    if suite in ("smoke", "reference", "large"):
        size, steps = {
            "smoke": ("small", 10),
            "reference": ("medium", 40),
            "large": ("large", 400),
        }[suite]
        cases = [
            Scenario(n, d, size, steps=steps, group=suite) for d, n in REFERENCE.items()
        ]
        if suite == "reference":
            # Keep a displacement-based frame and a generic fiber control even when
            # the rotating seeds all happen to select specialized kernels.
            cases.extend(
                [
                    Scenario(17, "rc-frame", size, group=suite),
                    Scenario(2, "mixed", size, group=suite),
                ]
            )
        return cases
    if suite == "boundary":
        return [
            Scenario(derive(seed, f"boundary/{d}"), d, "medium", group="boundary")
            for d in ("rc-frame", "steel-frame", "mixed", "elastic-frame")
        ]
    if suite == "pr":
        rotating = [
            Scenario(
                derive(seed, f"pr/{d}"),
                d,
                "medium" if d != "megatall" else "small",
                group="rotating",
            )
            for d in DOMAINS
        ]
        return select("reference", seed) + rotating + select("boundary", seed)
    if suite in ("explore", "nightly"):
        return [
            Scenario(derive(seed, f"explore/{d}/{i}"), d, group="explore")
            for i in range(32 if suite == "nightly" else 1)
            for d in DOMAINS
        ]
    raise ValueError(f"unknown suite {suite}")
