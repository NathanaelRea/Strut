import { defineConfig } from "@playwright/test";

const baseURL = "http://127.0.0.1:18875";
export default defineConfig({
  testDir: "tests",
  timeout: 45000,
  workers: 1,
  use: {
    baseURL,
    viewport: { width: 1440, height: 900 },
    launchOptions: {
      executablePath: process.env.CHROMIUM_PATH,
      args: ["--disable-gpu", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
    },
  },
  webServer: {
    command: "uv run --no-project ../serve.py --engine fake --port 18875 --saved-runs test-results/runs",
    url: baseURL,
    stdout: "ignore",
    stderr: "ignore",
  },
});
