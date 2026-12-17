// @ts-check
import { execFileSync } from "node:child_process";
import { mkdtempSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, join } from "node:path";
import { pathToFileURL } from "node:url";
import { build } from "vite";

// Use the same raw imports, includes, defines and program pairs as WebGL.
const dir = mkdtempSync(join(tmpdir(), "strut-shaders-"));
try {
  const result = await build({
    configFile: false,
    logLevel: "error",
    build: {
      outDir: dir,
      lib: { entry: "src/viewport/glsl.ts", formats: ["es"], fileName: () => "programs.mjs" },
    },
  });
  // Fail if a newly added shader never reaches the program bundle.
  const sources = new Set();
  for (const bundle of [result].flat()) {
    if (!("output" in bundle)) continue;
    for (const chunk of bundle.output) {
      if (chunk.type !== "chunk") continue;
      for (const id of chunk.moduleIds) sources.add(basename(id, "?raw"));
    }
  }
  for (const file of readdirSync("src/viewport/shaders")) {
    if (file.endsWith(".glsl") && !sources.has(file)) throw new Error(`Unused shader: ${file}`);
  }
  const programs = await import(pathToFileURL(join(dir, "programs.mjs")).href);
  for (const [name, pair] of Object.entries(programs)) {
    if (!Array.isArray(pair)) continue;
    const files = [name + ".vert", name + ".frag"];
    files.forEach((file, i) => writeFileSync(join(dir, file), pair[i]));
    execFileSync("glslangValidator", ["-l", ...files], { cwd: dir, stdio: "inherit" });
  }
} finally {
  rmSync(dir, { recursive: true, force: true });
}
