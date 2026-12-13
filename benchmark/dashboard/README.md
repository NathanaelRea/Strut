# Benchmark dashboard

The dashboard reads `history.jsonl` next to the page. For local development,
run these commands from the repository root with Node.js 24 and pnpm 12.21.0.

```sh
pnpm --dir benchmark/dashboard install --frozen-lockfile
git fetch origin bench-data
git show FETCH_HEAD:history.jsonl > benchmark/dashboard/history.jsonl
pnpm --dir benchmark/dashboard dev
```

Run `pnpm --dir benchmark/dashboard test` for the data helpers and
`pnpm --dir benchmark/dashboard build` for a strict TypeScript check and
production build. Vite uses relative asset URLs so the site can run under
the repository's GitHub Pages path.

Dashboard edits are checked separately from solver benchmarks. When the main
benchmark job appends a history row, it publishes the built HTML and assets
alongside the history on `bench-data`.
