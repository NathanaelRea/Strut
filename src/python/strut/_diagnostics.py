"""Inspect local GUI history without starting the solver or GUI server."""

import argparse
import json
import sqlite3
from datetime import datetime
from pathlib import Path

from ._database import Database, default_database_path


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="strut diagnostics", description=__doc__)
    parser.add_argument(
        "query", nargs="?", default="", help="Search script paths and messages"
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=None,
        help=f"SQLite path (default: {default_database_path()})",
    )
    parser.add_argument("--kind", choices=["open", "inspection", "run"], default="")
    parser.add_argument(
        "--status",
        choices=["success", "failed", "cancelled", "running", "regression", "resolved"],
        default="",
    )
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Group the latest matching outcome per model and operation, and list common errors",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Include complete event details and total matching count",
    )
    args = parser.parse_args(argv)
    if not 1 <= args.limit <= 200 or args.offset < 0:
        parser.error("Expected a limit of 1 to 200 and a non-negative offset")
    path = (args.database or default_database_path()).expanduser()
    try:
        if not path.exists():
            if args.database is not None:
                parser.error(f"No database at {path}")
            result = (
                {"outcomes": [], "failures": []}
                if args.summary
                else {"items": [], "total": 0}
            )
        else:
            database = Database(path, read_only=True)
            query = database.summary if args.summary else database.history
            result = query(
                q=args.query,
                kind=args.kind,
                status=args.status,
                limit=args.limit,
                offset=args.offset,
            )
    except (OSError, sqlite3.Error, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    if args.summary:
        print(f"Latest matching outcome per model and operation in {path}")
        for row in result["outcomes"]:
            print(row["models"], row["kind"], row["operation"], row["status"])
        for row in result["failures"]:
            print(row["models"], row["message"] or "(no message)")
        return
    print(f"{result['total']} matching events in {path}")
    for event in result["items"]:
        stamp = datetime.fromtimestamp(event["startedAt"] / 1000).isoformat(
            sep=" ", timespec="seconds"
        )
        flags = " ".join(
            label for label in ("regression", "resolved") if event.get(label)
        )
        duration = event.get("durationMs")
        elapsed = f"{duration} ms" if duration is not None else ""
        print(stamp, event["kind"], event["status"], event["path"], elapsed, flags)
        if event.get("message"):
            print("  ", event["message"].splitlines()[0])
