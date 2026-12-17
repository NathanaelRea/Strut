#!/usr/bin/env bash
set -euo pipefail

uv tool install --managed-python --python "$PYTHON_VERSION" wheelhouse/*.whl
python="$UV_TOOL_DIR/strut-fea/bin/python"
launcher="$UV_TOOL_BIN_DIR/strut"
# A silent fallback would pass the numerical smoke tests even with a broken compiler.
"$python" -I -c 'import strut.opensees, strut._native as m; assert "build-" in m.__file__, m.__file__'
"$launcher" optimize --show
"$launcher" calibrate --show | "$python" -I -c 'import json, sys; assert json.load(sys.stdin)["calibration"] is None'
env -i "$python" -I scripts/smoke_test_wheel.py "$launcher"
sh scripts/release/smoke_cli.sh "$launcher"
