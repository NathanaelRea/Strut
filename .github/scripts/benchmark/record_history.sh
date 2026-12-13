#!/usr/bin/env bash
set -euo pipefail

uv run scripts/bench_history.py record benchmark.json "$MAIN_SHA" \
  "$(git -C .bench-anchor rev-parse HEAD)" > benchmark-row.json
git config user.name 'github-actions[bot]'
git config user.email '41898282+github-actions[bot]@users.noreply.github.com'
history_worktree=$(mktemp -d)
git worktree add --detach "$history_worktree" "${MAIN_SHA}"
source_worktree="$PWD"
row="$source_worktree/benchmark-row.json"
cd "$history_worktree"
for attempt in 1 2 3; do
  if git -C "$source_worktree" ls-remote --exit-code --heads origin bench-data; then
    git -C "$source_worktree" fetch origin refs/heads/bench-data:refs/remotes/origin/bench-data
    git switch --detach origin/bench-data
  else
    status=$?
    if [[ "$status" != 2 ]]; then exit "$status"; fi
    git switch --orphan "bench-data-init-$attempt"
  fi
  if [[ -f history.jsonl ]] && jq -es --arg sha "$MAIN_SHA" 'any(.[]; .main_sha == $sha)' history.jsonl >/dev/null; then
    exit 0
  fi
  cat "$row" >> history.jsonl
  # Publish the dashboard from main with each row; Pages serves this branch.
  dashboard="$source_worktree/benchmark/dashboard/dist"
  git rm -r --ignore-unmatch -- assets
  cp "$dashboard/index.html" index.html
  cp -R "$dashboard/assets" assets
  touch .nojekyll
  git add history.jsonl index.html assets .nojekyll
  git commit -m "Record benchmark for ${MAIN_SHA:0:12}"
  if git -C "$source_worktree" push origin "$(git rev-parse HEAD):refs/heads/bench-data"; then exit 0; fi
  if [[ "$attempt" == 3 ]]; then break; fi
  if git -C "$source_worktree" fetch origin refs/heads/bench-data:refs/remotes/origin/bench-data; then
    if git merge-base HEAD origin/bench-data >/dev/null; then
      if git rebase origin/bench-data; then
        if git -C "$source_worktree" push origin "$(git rev-parse HEAD):refs/heads/bench-data"; then exit 0; fi
      else
        git rebase --abort
      fi
    fi
  fi
  # Simultaneous appends can conflict at EOF, including the first row.
  echo "History push failed on attempt $attempt. Reapplying the row on the remote tip."
done
exit 1
