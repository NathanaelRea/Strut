"""Generate the field-by-field Mojo oracle from the CaseInput type graph."""

from collections import defaultdict
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1] / "src/mojo"
OUTPUT = ROOT / "engine_api/debug.mojo"


def render():
    sources = {path: path.read_text() for path in sorted(ROOT.rglob("*.mojo"))}
    structs = {}
    for path, source in sources.items():
        for match in re.finditer(
            r"^struct (\w+)[^:]*?(?:\):|:)[ \t]*\n((?:[ \t]+[^\n]*\n|\n)*)",
            source,
            re.M,
        ):
            fields = re.findall(r"^    var (\w+): ([^\n]+)", match[2], re.M)
            if fields:
                structs[match[1]] = (path, fields)

    # Recorder stream bindings and the reaction cache exist only in a live frontend.
    recorder_path, recorder_fields = structs["RecorderInput"]
    structs["RecorderInput"] = (
        recorder_path,
        [
            (name, kind)
            for name, kind in recorder_fields
            if name not in {"sink", "sink_stride", "reaction_cache"}
        ],
    )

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
    aliases = {}
    imported = defaultdict(dict)
    public_aliases = defaultdict(list)
    for path, source in sources.items():
        aliases[path] = dict(
            re.findall(
                r"^comptime (\w+) = ((?:List|Array|StaticTuple|Tuple|Optional|SIMD)\[[^\n]*\])$",
                source,
                re.M,
            )
        )
        for name in aliases[path]:
            if not name.startswith("_"):
                public_aliases[name].append(path)
        for module, multiline, single in re.findall(
            r"^from ([.\w]+) import (?:\(([^)]*)\)|([^\n]+))", source, re.M
        ):
            absolute = module.lstrip(".")
            relative_levels = len(module) - len(absolute)
            directory = path.parents[relative_levels - 1] if relative_levels else ROOT
            target = directory.joinpath(*absolute.split("."))
            module_path = target.with_suffix(".mojo")
            if module_path not in sources:
                module_path = target / "__init__.mojo"
            if module_path not in sources:
                continue
            for entry in (multiline or single).split(","):
                names = entry.strip().split(" as ")
                if names[0]:
                    imported[path][names[-1]] = (module_path, names[0])

    # Fixed-size counts can name module constants (e.g. `6 * WALL3D_DOFS`).
    constants = {}
    for path, source in sources.items():
        module = ".".join(path.relative_to(ROOT).with_suffix("").parts)
        for name in re.findall(r"^comptime (\w+)\s*(?::[^=\n]+)?=", source, re.M):
            constants.setdefault(name, module)

    def import_constants(count):
        for name in re.findall(r"[A-Za-z_]\w*", count):
            if name in constants:
                imports[constants[name]].add(name)

    simd_items = {
        "bool": "Bool",
        "int": "Int",
        "float64": "Float64",
        "int8": "Int8",
        "int16": "Int16",
        "int32": "Int32",
        "int64": "Int64",
        "uint8": "UInt8",
        "uint16": "UInt16",
        "uint32": "UInt32",
        "uint64": "UInt64",
    }

    def find_alias(kind, path):
        visited = set()
        while (path, kind) not in visited:
            visited.add((path, kind))
            if kind in aliases[path]:
                return aliases[path][kind], path
            if kind not in imported[path]:
                break
            path, kind = imported[path][kind]
        # Some generated layouts refer to a public alias from a substituted type.
        owners = public_aliases[kind]
        if len(owners) == 1:
            return aliases[owners[0]][kind], owners[0]
        return None

    def normalize(kind, path):
        if resolved := find_alias(kind, path):
            kind, path = resolved
        # Fixed-width SIMD fields dump like fixed-size arrays of their scalar.
        if match := re.fullmatch(r"SIMD\[DType\.(\w+), (\d+)\]", kind):
            kind = f"StaticTuple[{simd_items[match[1]]}, {match[2]}]"
        return kind, path

    def write_field(lines, expression, kind, path, indent):
        kind, path = normalize(kind, path)
        add = lambda line: lines.append(" " * indent + line)
        if kind == "Float64":
            add(f'out += String(bitcast[DType.uint64]({expression}), "\\n")')
        elif kind in {
            "Int",
            "Bool",
            "Int8",
            "Int16",
            "Int32",
            "Int64",
            "UInt8",
            "UInt16",
            "UInt32",
            "UInt64",
        }:
            add(f'out += String({expression}, "\\n")')
        elif kind == "String":
            add(f'out += String({expression}.byte_length(), ":", {expression}, "\\n")')
        elif kind.startswith("Optional["):
            add(f'out += String(Bool({expression}), "\\n")')
            add(f"if {expression}:")
            write_field(lines, expression + ".value()", kind[9:-1], path, indent + 4)
        elif kind.startswith("ArcPointer["):
            write_field(lines, expression + "[]", kind[11:-1], path, indent)
        elif kind.startswith("Tuple["):
            for index, item in enumerate(kind[6:-1].split(", ")):
                write_field(lines, f"{expression}[{index}]", item, path, indent)
        elif match := re.fullmatch(r"(List|Array|StaticTuple)\[(.*)\]", kind):
            container, items = match.groups()
            if container == "List":
                item, count = items, f"len({expression})"
            else:
                item, count = items.rsplit(", ", 1)
                import_constants(count)
            add(f'out += String({count}, "\\n")')
            # One loop variable per nesting level, or nested arrays read
            # only their diagonal.
            index = f"i{indent}"
            add(f"for {index} in range({count}):")
            write_field(lines, f"{expression}[{index}]", item, path, indent + 4)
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
            write_field(lines, f"value.{name}", field_type, path, 4)

    comparisons = {}

    def compare_field(lines, left, right, kind, path, indent):
        kind, path = normalize(kind, path)

        def add(line):
            lines.append(" " * indent + line)

        if kind in {"Float64", "String"} | {
            "Int",
            "Bool",
            "Int8",
            "Int16",
            "Int32",
            "Int64",
            "UInt8",
            "UInt16",
            "UInt32",
            "UInt64",
        }:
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
                lines,
                left + ".value()",
                right + ".value()",
                kind[9:-1],
                path,
                indent + 4,
            )
        elif kind.startswith("Tuple["):
            for index, item in enumerate(kind[6:-1].split(", ")):
                compare_field(
                    lines, f"{left}[{index}]", f"{right}[{index}]", item, path, indent
                )
        elif match := re.fullmatch(r"(List|Array|StaticTuple)\[(.*)\]", kind):
            container, items = match.groups()
            if container == "List":
                item, count = items, f"len({left})"
                add(f"if {count} != len({right}):")
                add("    return False")
            else:
                item, count = items.rsplit(", ", 1)
                import_constants(count)
            index = f"i{indent}"
            add(f"for {index} in range({count}):")
            compare_field(
                lines, f"{left}[{index}]", f"{right}[{index}]", item, path, indent + 4
            )
        else:
            compare_struct(kind)
            add(f"if not _equal_{kind}({left}, {right}):")
            add("    return False")

    def compare_struct(kind):
        if kind in comparisons:
            return
        path, fields = structs[kind]
        lines = [f"def _equal_{kind}(left: {kind}, right: {kind}) -> Bool:"]
        comparisons[kind] = lines
        for name, field_type in fields:
            if kind == "AnalysisInput" and name in {
                "steps",
                "start_time",
                "has_start_time",
            }:
                continue
            compare_field(lines, f"left.{name}", f"right.{name}", field_type, path, 4)
        lines.append("    return True")

    def compare_stage(name, fields):
        lines = [f"def {name}(left: StageInput, right: StageInput) -> Bool:"]
        path, stage_fields = structs["StageInput"]
        for field, field_type in stage_fields:
            if field in fields:
                compare_field(
                    lines, f"left.{field}", f"right.{field}", field_type, path, 4
                )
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
