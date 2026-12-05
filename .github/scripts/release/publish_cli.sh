#!/usr/bin/env bash
set -euo pipefail

if gh release view "$GITHUB_REF_NAME" --json tagName >/dev/null; then
  gh release upload "$GITHUB_REF_NAME" cli/*.tar.gz cli/*.sha256 --clobber
else
  gh release create "$GITHUB_REF_NAME" cli/*.tar.gz cli/*.sha256 --verify-tag --generate-notes
fi
