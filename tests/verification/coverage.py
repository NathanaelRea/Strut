"""Sparse family-by-property evidence, joined only within a factory namespace."""

from collections import Counter


def inventory_gaps(inventory, records):
    observed = {
        (r["case"]["kind"], r["case"]["family"])
        for r in records
        if "execution" not in r["claims"]
    }
    gaps = {}
    for kind, groups in inventory.items():
        eligible = [row["names"] for row in groups if "excluded_reason" not in row]
        if any(
            not isinstance(names, list)
            or not names
            or not all(isinstance(n, str) and n for n in names)
            for names in eligible
        ):
            raise ValueError(f"Invalid factory aliases for {kind}")
        missing = [
            names for names in eligible if not any((kind, n) in observed for n in names)
        ]
        gaps[kind] = {
            "eligible": len(eligible),
            "probed": len(eligible) - len(missing),
            "unprobed": missing,
        }
    return gaps


def property_matrix(records, inventory=None):
    """Retain mixed verdicts for the same property across scenarios."""
    aliases = {}
    matrix = {}
    if inventory:
        for kind, groups in inventory.items():
            for group in groups:
                if "excluded_reason" in group:
                    continue
                names = group["names"]
                canonical = names[0]
                matrix.setdefault(kind, {})[canonical] = {}
                for name in names:
                    aliases[kind, name] = canonical
    for record in records:
        case = record["case"]
        kind, name = case["kind"], case["family"]
        family = aliases.get((kind, name), name)
        claims = matrix.setdefault(kind, {}).setdefault(family, {})
        for key, claim in record["claims"].items():
            claims.setdefault(key, Counter())[claim["verdict"]] += 1
    return matrix


def coverage_markdown(engines):
    lines = [
        "# Independent evidence by factory and property",
        "",
        (
            "Counts refer to claims on the tested parameter sets. Several verdicts can coexist for a property. "
            "A blank property has no evidence here. Applicability to untested options is unknown. "
            "Only primary factories receive credit. An execution error describes the harness or solve."
        ),
        "",
    ]
    for engine, result in engines.items():
        lines.extend([f"## {engine}", ""])
        if "coverage" in result:
            for kind, gaps in result["coverage"].items():
                lines.append(
                    f"- {kind} covered {gaps['probed']} of {gaps['eligible']} eligible families."
                )
            lines.append("")
        else:
            lines.extend(
                [
                    "Only requested families are shown. Supply an inventory to list gaps.",
                    "",
                ]
            )
        lines += [
            "| Namespace | Family | Property | Evidence |",
            "| --- | --- | --- | --- |",
        ]
        for kind, families in result["property_matrix"].items():
            for family, properties in sorted(families.items()):
                if not properties:
                    lines.append(f"| {kind} | {family} | — | unprobed |")
                for key, counts in sorted(properties.items()):
                    verdicts = ", ".join(
                        f"{n} {status}" for status, n in sorted(counts.items())
                    )
                    lines.append(f"| {kind} | {family} | {key} | {verdicts} |")
        lines.append("")
    return "\n".join(lines)
