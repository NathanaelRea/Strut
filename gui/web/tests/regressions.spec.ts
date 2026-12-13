import { expect, test } from "@playwright/test";
import { compile } from "../src/features/tables/query.js";
import type { RunEvent } from "../src/contract.js";

test("run events preserve run-wide frame counts after a model change", async ({ page }) => {
  await page.route("**/api/runs/post-wipe/events?since=*", (route) => {
    const since = new URL(route.request().url()).searchParams.get("since");
    return route.fulfill({
      json:
        since === "0"
          ? { next: 1, status: "running", events: [{ kind: "model", firstFrame: 5 }] }
          : {
              next: 3,
              status: "completed",
              events: [
                { kind: "analyze", frames: 5 },
                { kind: "progress", frames: 7 },
              ],
            },
    });
  });
  await page.route("**/api/runs/post-wipe/frames/meta?since=*", (route) =>
    route.fulfill({ json: { next: 7, firstFrame: 5, status: "completed" } }),
  );
  await page.goto("/?api=mock&renderer=canvas2d");

  const events = await page.evaluate(async () => {
    const { createHttpApi }: typeof import("../src/api/http.js") = await import("/src/api/http.js" as string);
    return new Promise<RunEvent[]>((resolve, reject) => {
      const received: RunEvent[] = [];
      createHttpApi().watchRun("post-wipe", {
        onEvents: (_, batch) => received.push(...batch),
        onMeta: () => {},
        onError: reject,
        onEnd: () => resolve(received),
      });
    });
  });

  expect(events).toEqual([
    { kind: "model", firstFrame: 5 },
    { kind: "analyze", frames: 5 },
    { kind: "progress", frames: 7 },
  ]);
});

test("element connectivity supports inclusion and exclusion and rejects ordering", () => {
  const connectivity = [
    [10, 20],
    [20, 30],
  ];
  const query = (text: string) =>
    compile(text, {
      fields: {},
      words: () => null,
      nodeOf: (tag: number) => (i: number) => connectivity[i].includes(tag),
    });
  const equal = query("node=10");
  const unequal = query("node!=10");
  const ordered = query("node>10");

  expect([equal.test?.(0), equal.test?.(1), equal.error]).toEqual([true, false, null]);
  expect([unequal.test?.(0), unequal.test?.(1), unequal.error]).toEqual([false, true, null]);
  expect(ordered.test).toBeNull();
  expect(ordered.error).toContain("Node connectivity supports only");
});

test("a shader initialization failure falls back to a working 2D viewport", async ({ page }) => {
  const errors: Error[] = [];
  page.on("pageerror", (error) => errors.push(error));
  await page.addInitScript(() => {
    const original = WebGL2RenderingContext.prototype.getShaderParameter;
    WebGL2RenderingContext.prototype.getShaderParameter = function (shader, parameter) {
      if (parameter === this.COMPILE_STATUS) return false;
      return original.call(this, shader, parameter);
    };
  });
  const warning = page.waitForEvent("console", {
    predicate: (message) => message.text().includes("WebGL2 renderer failed, using canvas2d"),
  });

  await page.goto("/?api=mock&bench=1");
  await page.locator(".shell-recent").first().click();
  await warning;
  await expect(page.locator(".shell-status")).toContainText("Canvas 2D");
  const stage = page.locator(".vp-stage");
  const canvas = stage.locator("canvas.vp-canvas");
  await expect(stage.locator("canvas")).toHaveCount(1);
  await expect(canvas).toBeVisible();
  expect(await canvas.evaluate((element: HTMLCanvasElement) => !!element.getContext("2d"))).toBe(true);
  await page.keyboard.press("b");
  await expect(canvas).toHaveClass(/is-box/);
  expect(errors).toEqual([]);
});

test("cancellation sends JSON even without parameters", async ({ page }) => {
  await page.route("**/api/runs/example/cancel", (route) => route.fulfill({ json: {} }));
  await page.goto("/?api=mock&renderer=canvas2d");
  const request = page.waitForRequest("**/api/runs/example/cancel");
  await page.evaluate(async () => {
    const { createHttpApi }: typeof import("../src/api/http.js") = await import("/src/api/http.js" as string);
    await createHttpApi().cancelRun("example");
  });
  const cancel = await request;
  expect(cancel.method()).toBe("POST");
  expect(cancel.headers()["content-type"]).toBe("application/json");
  expect(cancel.postDataJSON()).toEqual({});
});
