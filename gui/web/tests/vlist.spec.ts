import { expect, test, type BrowserModules } from "./browser-modules.js";

test("virtual list keeps visible rows in visual DOM order while scrolling and resizing", async ({ page }) => {
  await page.goto("/?api=mock");
  const result = await page.evaluate(async () => {
    const { createVirtualList }: BrowserModules = await import("/__playwright_modules.js" as string);
    const list = createVirtualList({
      count: 500,
      rowHeight: 20,
      overscan: 3,
      createRow: () => {
        const row = document.createElement("div");
        row.append(document.createElement("input"));
        return row;
      },
      renderRow: (row, i) => {
        row.dataset.index = String(i);
      },
    });
    list.el.style.cssText = "position:fixed;top:0;left:0;width:300px;height:200px;overflow:auto";
    document.body.append(list.el);
    const frame = () => new Promise((resolve) => requestAnimationFrame(() => resolve(null)));
    const order = () =>
      [...list.sizer.children]
        .filter((row) => !(row as HTMLElement).hidden)
        .map((row) => Number((row as HTMLElement).dataset.index));
    const sorted = (xs: number[]) => xs.every((x, k) => k === 0 || xs[k - 1] < x);
    const failures: string[] = [];
    const check = (label: string) => {
      const xs = order();
      if (!sorted(xs)) failures.push(`${label}: ${xs.join(",")}`);
    };
    await frame();
    check("initial");
    for (const top of [20, 60, 61, 300, 1200, 1190, 900, 40, 0, 4000, 9800, 5000, 0]) {
      list.el.scrollTop = top;
      list.el.dispatchEvent(new Event("scroll"));
      check(`scrollTop ${top}`);
    }
    for (const height of [400, 120, 260]) {
      list.el.style.height = `${height}px`;
      await frame();
      await frame();
      check(`height ${height}`);
    }
    list.setCount(300);
    check("setCount");

    // A one-row scroll moves only the reassigned row and leaves a focused row alone.
    list.el.scrollTop = 2000;
    list.el.dispatchEvent(new Event("scroll"));
    const focused = list.rowAt(102)!.querySelector("input")!;
    focused.focus();
    let moves = 0;
    const watch = new MutationObserver((records) => {
      for (const r of records) moves += r.removedNodes.length;
    });
    watch.observe(list.sizer, { childList: true });
    const steps: number[] = [];
    for (const top of [2020, 2040, 2020, 2000, 1980]) {
      list.el.scrollTop = top;
      list.el.dispatchEvent(new Event("scroll"));
      await Promise.resolve();
      steps.push(moves);
      moves = 0;
      check(`focused scrollTop ${top}`);
    }
    watch.disconnect();
    const stillFocused = document.activeElement === focused;
    list.destroy();
    return { failures, steps, stillFocused };
  });
  expect(result.failures).toEqual([]);
  expect(result.steps).toEqual([1, 1, 1, 1, 1]);
  expect(result.stillFocused).toBe(true);
});
