import { defineConfig } from "@playwright/test";

const port = Number(process.env.STRUT_GUI_TEST_PORT ?? 18875);
const baseURL = `http://127.0.0.1:${port}`;
export default defineConfig({
  testDir: "tests",
  timeout: 45000,
  workers: 1,
  use: {
    baseURL,
    screenshot: "only-on-failure",
    viewport: { width: 1440, height: 900 },
    launchOptions: {
      executablePath: process.env.CHROMIUM_PATH,
      args: ["--disable-gpu", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
    },
  },
  webServer: {
    command: `uv run --no-project ../serve.py --engine fake --port ${port} --saved-runs test-results/runs`,
    url: baseURL,
    stdout: "ignore",
    stderr: "ignore",
  },
});
