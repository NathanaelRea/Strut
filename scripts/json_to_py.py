#!/usr/bin/env python3
"""Generate an OpenSeesPy script from solver JSON."""

import argparse
from pathlib import Path

from json_to_tcl import emit_case
from opensees_script_writer import PythonWriter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("json_file", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    emit_case(args.json_file, args.output, PythonWriter)


if __name__ == "__main__":
    main()
