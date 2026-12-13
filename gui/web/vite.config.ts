import { readFile } from "node:fs/promises";
import { defineConfig } from "vite";

export default defineConfig({
  base: "./",
  server: { host: "127.0.0.1" },
  build: {
    rolldownOptions: {
      input: { index: "index.html", kit: "kit.html" },
      output: {
        // The Python launcher and release staging expect this entry path.
        entryFileNames: ({ name }) => (name === "index" ? "src/main.js" : "assets/[name]-[hash].js"),
        assetFileNames: ({ names }) =>
          names[0]?.endsWith(".woff2") ? "fonts/[name][extname]" : "assets/[name]-[hash][extname]",
        codeSplitting: {
          includeDependenciesRecursively: false,
          groups: [
            { name: "results", test: /\/src\/features\/(plots|tables|modes|member|response|storeys)\// },
            { name: "features", test: /\/src\/features\// },
          ],
        },
      },
    },
  },
  plugins: [
    {
      name: "font-licenses",
      apply: "build",
      async generateBundle() {
        const licenses = {
          "IBM-Plex-Sans": "@fontsource-variable/ibm-plex-sans/LICENSE",
          "IBM-Plex-Mono": "@fontsource/ibm-plex-mono/LICENSE",
        };
        for (const [name, path] of Object.entries(licenses)) {
          this.emitFile({
            type: "asset",
            fileName: `fonts/OFL-${name}.txt`,
            source: await readFile(new URL(import.meta.resolve(path))),
          });
        }
      },
    },
  ],
});
