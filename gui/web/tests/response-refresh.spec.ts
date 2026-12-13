import { expect, test, type BrowserModules } from "./browser-modules.js";
import { globalHistory } from "../src/features/response/history.js";

test("align live displacement and reaction snapshots without pairing different times", async () => {
  const node = { times: [0, 1, 2], ux: [3, 4, 5] };
  const base = { times: new Float64Array([0, 1]), fx: new Float32Array([10, 20]) };
  const app = {
    getState: () => ({ run: { firstFrame: 8, status: "running" } }),
    loadNodeHistory: () => ({ data: node }),
    loadReactions: () => ({ data: base }),
  };
  const h = await globalHistory(app, 1, "x");
  expect([...h.frames]).toEqual([8, 9]);
  expect([...h.times]).toEqual([0, 1]);
  expect([...h.x]).toEqual([3, 4]);
  expect([...h.y]).toEqual([10, 20]);
  node.times = [0];
  expect([...(await globalHistory(app, 1, "x")).y]).toEqual([10]);
  node.times = [0, 1.5];
  await expect(globalHistory(app, 1, "x")).rejects.toThrow("matching recorded frames");
});

test("slow reads coalesce bursts, recover from a missed refresh and update the existing time plots", async ({
  page,
}) => {
  await page.goto("/?api=mock&renderer=canvas2d");
  const panel = await page.evaluateHandle(async () => {
    const { responseFeature }: BrowserModules = await import("/__playwright_modules.js" as string);
    const host = document.createElement("div");
    host.id = "synthetic-response";
    Object.assign(host.style, { position: "fixed", inset: "0", zIndex: "100", background: "white" });
    document.body.append(host);
    const state = {
      run: { id: "a", status: "running", firstFrame: 0, count: 2, histories: new Map(), reactions: {} },
      fields: { manifest: { data: {} } },
      playback: { mode: "follow-live" },
      view: { digits: 4, units: { length: "m", force: "kN", time: "s" }, resultMode: "frame" },
      selection: { primary: null },
      engineering: {},
    };
    const notify: Array<() => void> = [];
    const commands = new Map();
    let tick: () => void;
    let reads = 0,
      fail = false,
      release: () => void,
      gate: Promise<void> | null = null;
    const range = (n: number) => Array.from({ length: n }, (_, i) => i);
    const app = {
      getState: () => state,
      currentModel: () => ({ geometry: { nodeIds: [1] } }),
      resultSuspension: () => null,
      getPlayhead: () => ({ frame: state.run.count - 1, shownFrame: state.run.count - 1 }),
      subscribePlayhead: (fn: () => void) => {
        tick = fn;
        return () => {};
      },
      frameAddress: (i: number) => ({
        frame: i + 1,
        label: "Sample " + (i + 1),
        kind: "transient",
        call: i < 5 ? 1 : 2,
      }),
      registerCommand: ({ id, run }) => {
        commands.set(id, run);
        return () => {};
      },
      runCommand: () => {},
      select: (selector, callback) => {
        let last = selector(state);
        callback(last, state);
        notify.push(() => {
          const next = selector(state);
          if (next !== last) {
            last = next;
            callback(next, state);
          }
        });
        return () => {};
      },
      loadNodeHistory: async () => {
        reads++;
        const times = range(state.run.count);
        if (gate) await gate;
        if (fail) throw Error("transient read failure");
        return { data: { times, ux: times } };
      },
      loadReactions: () => {
        const times = range(state.run.count);
        return { data: { times, fx: times } };
      },
    };
    responseFeature.panels[0].mount(host, app);
    commands.get("response.global")();
    commands.get("response.view")();
    const advance = (count: number) => {
      state.run.count = count;
      state.fields.manifest.data = {};
      notify.forEach((fn) => fn());
      tick();
    };
    return {
      advance,
      reads: () => reads,
      fail: (value: boolean) => {
        fail = value;
      },
      block: () => {
        gate = new Promise<void>((r) => {
          release = r;
        });
      },
      unblock: () => {
        gate = null;
        release();
      },
    };
  });
  const charts = page.locator("#synthetic-response .ui-chart-base");
  const readout = page.locator("#synthetic-response .response-readout");
  await expect(charts).toHaveCount(2);
  await expect(readout).toContainText("Sample 2");
  const nodes = await charts.elementHandles();
  const edit = page.locator("#synthetic-response").getByRole("spinbutton", { name: "Displacement node" });
  const original = await edit.inputValue();
  await edit.focus();
  await edit.fill("123");
  const initial = await panel.evaluate((p) => {
    p.block();
    const n = p.reads();
    p.advance(3);
    return n;
  });
  await expect.poll(() => panel.evaluate((p) => p.reads())).toBe(initial + 1);
  await panel.evaluate(async (p) => {
    for (let i = 4; i <= 12; i++) {
      p.advance(i);
      await new Promise(requestAnimationFrame);
    }
  });
  expect(await panel.evaluate((p) => p.reads())).toBe(initial + 1);
  await expect(readout).toContainText("Sample 2");
  await panel.evaluate((p) => p.unblock());
  await expect(readout).toContainText("Sample 12");
  await expect(page.getByRole("button", { name: /Analysis call: Call 2/ })).toBeVisible();
  expect(await panel.evaluate((p) => p.reads())).toBe(initial + 2);
  await panel.evaluate((p) => {
    p.fail(true);
    p.advance(13);
  });
  await expect.poll(() => panel.evaluate((p) => p.reads())).toBe(initial + 3);
  await expect(readout).toContainText("Sample 12");
  await panel.evaluate((p) => {
    p.fail(false);
    p.advance(14);
  });
  await expect(readout).toContainText("Sample 14");
  await expect(edit).toBeFocused();
  await expect(edit).toHaveValue("123");
  await edit.press("Escape");
  await expect(edit).toHaveValue(original);
  for (const canvas of nodes) expect(await canvas.evaluate((c) => c.isConnected)).toBe(true);
});
