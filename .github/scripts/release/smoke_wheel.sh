#!/usr/bin/env bash
set -euo pipefail

uv tool install --no-index --managed-python --python "$PYTHON_VERSION" wheelhouse/*.whl
python="$UV_TOOL_DIR/strut-fea/bin/python"
launcher="$UV_TOOL_BIN_DIR/strut"
# Both frontends must work from the wheel alone, without a compiler or a writable cache.
export STRUT_CACHE_DIR=/dev/null/strut
"$python" -I -c 'from pathlib import Path; import strut.opensees, strut._native as m; from strut._cpu import bundled_directory; assert Path(m.__file__).parent == bundled_directory(Path(strut.__file__).parent)'
"$launcher" optimize --show
"$launcher" calibrate --show | "$python" -I -c 'import json, sys; assert json.load(sys.stdin)["calibration"] is None'
env -i "$python" -I scripts/smoke_test_wheel.py "$launcher"
sh scripts/release/smoke_cli.sh "$launcher"
