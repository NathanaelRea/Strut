"""Generate the field-by-field Mojo oracle from the CaseInput type graph."""

from collections import defaultdict
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1] / "src/mojo"
OUTPUT = ROOT / "engine_api/debug.mojo"


def render():
    structs = {}
    for path in sorted(ROOT.rglob("*.mojo")):
        for match in re.finditer(
            r"^struct (\w+)[^:]*?(?:\):|:)[ \t]*\n((?:[ \t]+[^\n]*\n|\n)*)",
            path.read_text(),
            re.M,
        ):
            fields = re.findall(r"^    var (\w+): ([^\n]+)", match[2], re.M)
            if fields:
                structs[match[1]] = (path, fields)

    # The generic material definition has two concrete input layouts.
    material = ROOT / "materials/uniaxial/core.mojo"
    definition = material.read_text().split("struct UniMaterialDefinition[", 1)[1]
    fields = re.findall(
        r"^    var (\w+): ([^\n]+)", definition.split("    @", 1)[0], re.M
    )
    for name, components in {
        "UniMaterialDef": "Optional[ArcPointer[List[ParallelComponent]]]",
        "UniMaterialLeafDef": "Bool",
    }.items():
        structs[name] = (
            material,
            [
                (name, components if value == "Self.Components" else value)
                for name, value in fields
            ],
        )

    imports = defaultdict(set)
    generated = {}
    aliases = {
        "SoilVector": "StaticTuple[Float64, 6]",
        "PendulumSurfaces": "Array[Float64, 3]",
        "MultiFPEnvelope": "Array[Float64, 5]",
    }

    def write_field(lines, expression, kind, indent):
        kind = aliases.get(kind, kind)
        add = lambda line: lines.append(" " * indent + line)
        if kind == "Float64":
            add(f'out += String(bitcast[DType.uint64]({expression}), "\\n")')
        elif kind in {"Int", "Bool"}:
            add(f'out += String({expression}, "\\n")')
        elif kind == "String":
            add(f'out += String({expression}.byte_length(), ":", {expression}, "\\n")')
        elif kind.startswith("Optional["):
            add(f'out += String(Bool({expression}), "\\n")')
            add(f"if {expression}:")
            write_field(lines, expression + ".value()", kind[9:-1], indent + 4)
        elif kind.startswith("ArcPointer["):
            write_field(lines, expression + "[]", kind[11:-1], indent)
        elif kind.startswith("Tuple["):
            for index, item in enumerate(kind[6:-1].split(", ")):
                write_field(lines, f"{expression}[{index}]", item, indent)
        elif match := re.fullmatch(r"(List|Array|StaticTuple)\[(.*)\]", kind):
            container, items = match.groups()
            if container == "List":
                item, count = items, f"len({expression})"
            else:
                item, count = items.rsplit(", ", 1)
            add(f'out += String({count}, "\\n")')
            add(f"for i in range({count}):")
            write_field(lines, f"{expression}[i]", item, indent + 4)
        else:
            visit(kind)
            add(f"_dump_{kind}(out, {expression})")

    def visit(kind):
        if kind in generated:
            return
        path, fields = structs[kind]
        module = ".".join(path.relative_to(ROOT).with_suffix("").parts)
        imports[module].add(kind)
        lines = [f"def _dump_{kind}(mut out: String, value: {kind}):"]
        generated[kind] = lines
        for name, field_type in fields:
            lines.append(f'    out += "{name}\\n"')
            write_field(lines, f"value.{name}", field_type, 4)

    comparisons = {}

    def compare_field(lines, left, right, kind, indent):
        kind = aliases.get(kind, kind)

        def add(line):
            lines.append(" " * indent + line)

        if kind in {"Float64", "Int", "Bool", "String"}:
            condition = f"{left} != {right}"
            if indent + len(condition) + len("if :") > 100:
                condition = f"({condition})"
            add(f"if {condition}:")
            add("    return False")
        elif kind.startswith("Optional["):
            add(f"if Bool({left}) != Bool({right}):")
            add("    return False")
            add(f"if {left}:")
            compare_field(
                lines, left + ".value()", right + ".value()", kind[9:-1], indent + 4
            )
        elif match := re.fullmatch(r"(List|Array|StaticTuple)\[(.*)\]", kind):
            container, items = match.groups()
            if container == "List":
                item, count = items, f"len({left})"
                add(f"if {count} != len({right}):")
                add("    return False")
            else:
                item, count = items.rsplit(", ", 1)
            index = f"i{indent}"
            add(f"for {index} in range({count}):")
            compare_field(
                lines, f"{left}[{index}]", f"{right}[{index}]", item, indent + 4
            )
        else:
            compare_struct(kind)
            add(f"if not _equal_{kind}({left}, {right}):")
            add("    return False")

    def compare_struct(kind):
        if kind in comparisons:
            return
        _, fields = structs[kind]
        lines = [f"def _equal_{kind}(left: {kind}, right: {kind}) -> Bool:"]
        comparisons[kind] = lines
        for name, field_type in fields:
            if kind == "AnalysisInput" and name in {
                "steps",
                "start_time",
                "has_start_time",
            }:
                continue
            compare_field(lines, f"left.{name}", f"right.{name}", field_type, 4)
        lines.append("    return True")

    def compare_stage(name, fields):
        lines = [f"def {name}(left: StageInput, right: StageInput) -> Bool:"]
        for field, field_type in structs["StageInput"][1]:
            if field in fields:
                compare_field(lines, f"left.{field}", f"right.{field}", field_type, 4)
        lines.append("    return True")
        comparisons[name] = lines

    compare_stage(
        "same_stage_loads",
        {
            "pattern",
            "loads",
            "element_loads",
            "constant_loads",
            "constant_element_loads",
            "additional_plain_patterns",
        },
    )
    compare_stage(
        "same_stage_settings",
        {
            "analysis",
            "analysis_solver_chain_pool",
            "analysis_integrator_targets_pool",
            "rayleigh",
            "material_stages",
            "prescribed_pressures",
        },
    )

    visit("CaseInput")
    lines = [
        "# Generated by scripts/generate_case_input_dump.py.",
        "from std.memory import bitcast",
    ]
    lines.extend(
        f"from {module} import {', '.join(sorted(names))}"
        for module, names in sorted(imports.items())
    )
    lines.extend(
        [
            "",
            "",
            "def dump_case_input(input: CaseInput) -> String:",
            '    var out = String("CaseInput\\n")',
            "    _dump_CaseInput(out, input)",
            "    return out^",
        ]
    )
    for definition in [*generated.values(), *comparisons.values()]:
        lines.extend(["", "", *definition])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    OUTPUT.write_text(render())
