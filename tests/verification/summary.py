"""A compact view of the same independent verdicts recorded in report.json."""


def _cell(claim, case):
    if claim is None:
        return "—"
    verdict = claim["verdict"]
    if verdict == "contradicted":
        verdict = f"**{verdict}**"
    if "actual" in claim and len(claim["actual"]) == 1:
        return f"{verdict} ({claim['actual'][0]:.8g} vs {claim['expected'][0]:.8g})"
    if "observed_orders" in claim:
        return (
            verdict
            + " (orders "
            + ", ".join(f"{v:.4g}" for v in claim["observed_orders"])
            + ")"
        )
    if (
        claim["verdict"] == "contradicted"
        and "max_error" in claim
        and "worst_entry" not in claim
    ):
        return f"{verdict} (max error {claim['max_error']:.6g})"
    if "worst_entry" in claim:
        row, col = claim["worst_entry"]["output"], claim["worst_entry"]["input"]
        component = claim["columns"][col]["components"][row]
        estimate = (
            component["estimate"] * case["output_scale"][row] / case["input_scale"][col]
        )
        return f"{verdict} (K[{row},{col}] {claim['tangent'][row][col]:.8g} vs {estimate:.8g})"
    return verdict


def markdown(report):
    engines = report["engines"]
    lines = [
        "# Independent verification",
        "",
        (
            "Each verdict compares the observed response with its own mathematical check. "
            "For a derivative, the numbers show the reported entry and measured slope "
            "at the largest scaled absolute error among resolved entries. Indices start at zero."
        ),
        "",
        (
            "See [report.json](report.json) for the input history, numerical uncertainty, "
            "diagnostics and raw observations. See [coverage.md](coverage.md) for the "
            "family and property matrix. A dash indicates no claim for that engine."
        ),
        "",
        "| Case | Claim | " + " | ".join(engines) + " |",
        "| --- | --- |" + " --- |" * len(engines),
    ]
    witnesses = []
    for records in zip(*(e["cases"] for e in engines.values()), strict=True):
        case = records[0]["case"]
        name = case["name"]
        keys = dict.fromkeys(key for rec in records for key in rec["claims"])
        for key in keys:
            cells = [_cell(r["claims"].get(key), case) for r in records]
            lines.append(f"| {name} | {key} | " + " | ".join(cells) + " |")
        for engine, record in zip(engines, records):
            reduced = record["claims"].get("trial_replacement", {}).get("reduced")
            if reduced:
                witnesses.append(
                    f"- {engine} {name} · [trial]({reduced['trial_deck']}) "
                    f"and [control]({reduced['control_deck']})"
                )
    if witnesses:
        lines.extend(["", "## Reduced trial histories", "", *witnesses])
    return "\n".join(lines) + "\n"
