#!/usr/bin/env bash
set -euo pipefail

version=$(uvx --from 'setuptools-scm>=8' python -m setuptools_scm)
if [[ "${GITHUB_REF_NAME#v}" != "$version" ]]; then
  echo "Tag $GITHUB_REF_NAME does not match computed version $version" >&2
  exit 1
fi
