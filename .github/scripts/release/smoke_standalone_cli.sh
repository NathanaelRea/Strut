#!/usr/bin/env bash
set -euo pipefail

cd cli
sha256sum -c ./*.sha256
tar -xf ./*.tar.gz
cli_bin=("$PWD"/strut-*/bin/strut)
ln -s "${cli_bin[0]}" "$RUNNER_TEMP/strut"
cd ..
sh scripts/release/smoke_cli.sh "$RUNNER_TEMP/strut"
