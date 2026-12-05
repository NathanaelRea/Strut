#!/usr/bin/env bash
set -euo pipefail

marker='<!-- strut-benchmark -->'
{ echo "$marker"; cat benchmark.md; } > comment.md
# Preserve the fallback to creating a comment when listing finds no ID.
id=$({ gh api "repos/$GITHUB_REPOSITORY/issues/$PR/comments" --paginate \
  --jq ".[] | select(.body | startswith(\"$marker\")) | .id" || true; } | head -n1)
if [[ -n "$id" ]]; then
  gh api -X PATCH "repos/$GITHUB_REPOSITORY/issues/comments/$id" -F body=@comment.md >/dev/null
else
  gh api "repos/$GITHUB_REPOSITORY/issues/$PR/comments" -F body=@comment.md >/dev/null
fi
