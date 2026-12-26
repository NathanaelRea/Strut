#!/usr/bin/env bash
set -euo pipefail

uv run scripts/build_ground_motion.py
uv run python scripts/setup_reference_data.py install --fixtures-only
uv run python scripts/setup_opensees.py install
uv run python scripts/setup_superlu.py install
prefix=$(uv run python scripts/setup_opensees.py path --prefix)
echo "$prefix/bin" >> "$GITHUB_PATH"
