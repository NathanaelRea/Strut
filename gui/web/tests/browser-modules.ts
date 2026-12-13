import { fileURLToPath } from "node:url";
import { test as base } from "@playwright/test";
import { build } from "vite";

export { expect } from "@playwright/test";
export type BrowserModules = typeof import("./browser-exports.js");

// Browser tests can exercise individual modules while the Python server serves the production app.
export const test = base.extend<{ browserModules: void }, { browserModuleSource: string }>({
  browserModuleSource: [
    async ({}, use) => {
      const result = await build({
        configFile: false,
        logLevel: "silent",
        build: {
          write: false,
          minify: false,
          lib: {
            entry: fileURLToPath(new URL("browser-exports.ts", import.meta.url)),
            formats: ["es"],
          },
        },
      });
      const chunks = (Array.isArray(result) ? result : [result]).flatMap((output) =>
        "output" in output ? output.output : [],
      );
      const entry = chunks[0];
      if (chunks.length !== 1 || entry.type !== "chunk") {
        throw new Error("Expected one JavaScript chunk for Playwright browser modules");
      }
      await use(entry.code);
    },
    { scope: "worker" },
  ],
  browserModules: [
    async ({ page, browserModuleSource }, use) => {
      await page.route("**/__playwright_modules.js", (route) =>
        route.fulfill({ contentType: "text/javascript", body: browserModuleSource }),
      );
      await use();
    },
    { auto: true },
  ],
});
