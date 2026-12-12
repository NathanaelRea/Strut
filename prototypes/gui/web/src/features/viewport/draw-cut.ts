// Draw a section cut as a line in the viewport. The plane holds the two clicked model points and
// the view direction, so it is seen edge-on along the stroke; it keeps the side to the right of
// the stroke. Points snap to what the pointer is over (a node, or the point on an element).
import * as ui from "../../ui/index.js";
import { planeFromLine } from "../../state/resultants.js";

type Point = { x: number; y: number; z: number };
const fmt = (v: number) => String(+v.toPrecision(6));

/** Toward-the-eye direction for the renderer's orbit camera, or null without one. */
function viewDirection(renderer, verticalAxis: number) {
  const cam = renderer.camera?.();
  if (cam && Number.isFinite(cam.az) && Number.isFinite(cam.el)) {
    const ce = Math.cos(cam.el);
    return [ce * Math.sin(cam.az), -ce * Math.cos(cam.az), Math.sin(cam.el)];
  }
  // The canvas fallback has no orbit camera: assume a plan view along the vertical axis.
  return [0, 1, 2].map((k) => (k === verticalAxis ? 1 : 0));
}

export function mountDrawCut(app, stage: HTMLElement, canvas: HTMLElement, renderer) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("class", "vp-drawcut");
  svg.setAttribute("aria-hidden", "true");
  const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
  svg.append(line);
  const hint = ui.h("div", { class: "vp-drawcut-hint", role: "status", hidden: true });
  stage.append(svg, hint);
  const showLine = (on: boolean) => (svg.style.display = on ? "" : "none");
  showLine(false);
  let active = false,
    first: { world: Point; x: number; y: number } | null = null,
    pointer: Point | null = null;
  const stopPointer = app.subscribePointer((p) => (pointer = p));
  const local = (e: PointerEvent) => {
    const r = stage.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  };
  function say(text: string) {
    hint.textContent = text + " · Esc cancels";
  }
  function start() {
    if (!app.currentModel()?.geometry) return;
    active = true;
    first = null;
    hint.hidden = false;
    showLine(false);
    stage.classList.add("is-drawing-cut");
    say("Click the first point of the cut line on the model");
  }
  function stop() {
    active = false;
    first = null;
    hint.hidden = true;
    showLine(false);
    stage.classList.remove("is-drawing-cut");
  }
  function finish(a: Point, b: Point) {
    const s = app.getState(),
      vertical = s.organization.metadata.data?.verticalAxis ?? 2;
    const plane = planeFromLine([a.x, a.y, a.z], [b.x, b.y, b.z], viewDirection(renderer, vertical));
    if (!plane) {
      say("The two points coincide along the view. Click a second point elsewhere");
      return false;
    }
    const cut = app.addCut(
      "Drawn cut (" +
        [a.x, a.y, a.z].map(fmt).join(", ") +
        ") → (" +
        [b.x, b.y, b.z].map(fmt).join(", ") +
        ")",
      { plane },
    );
    app.setView({ activeCutId: cut.id });
    stop();
    if (app.getState().commands.has("storeys.cuts")) void app.runCommand("storeys.cuts");
    ui.showToast({
      title: cut.name,
      message: "Cut added. It keeps the side to the right of the line as drawn.",
    });
    return true;
  }
  const down = (e: PointerEvent) => {
    if (!active || e.button !== 0) return;
    e.preventDefault();
    e.stopImmediatePropagation();
    if (!pointer) {
      say("Point at a node or element to place the " + (first ? "second" : "first") + " point");
      return;
    }
    const at = local(e);
    if (!first) {
      first = { world: { ...pointer }, ...at };
      line.setAttribute("x1", String(at.x));
      line.setAttribute("y1", String(at.y));
      line.setAttribute("x2", String(at.x));
      line.setAttribute("y2", String(at.y));
      showLine(true);
      say("Click the second point. The cut keeps the side to the right of the line");
      return;
    }
    finish(first.world, pointer);
  };
  const move = (e: PointerEvent) => {
    if (!active || !first) return;
    const at = local(e);
    line.setAttribute("x2", String(at.x));
    line.setAttribute("y2", String(at.y));
  };
  const key = (e: KeyboardEvent) => {
    if (active && e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      stop();
    }
  };
  canvas.addEventListener("pointerdown", down, true);
  canvas.addEventListener("pointermove", move, true);
  window.addEventListener("keydown", key, true);
  const unregister = app.registerCommand({
    id: "viewport.drawCut",
    title: "Draw a section cut line in the viewport",
    group: "Viewport",
    enabled: (s) => !!s.script,
    run: start,
  });
  return {
    start,
    get active() {
      return active;
    },
    destroy() {
      unregister();
      stopPointer();
      canvas.removeEventListener("pointerdown", down, true);
      canvas.removeEventListener("pointermove", move, true);
      window.removeEventListener("keydown", key, true);
      svg.remove();
      hint.remove();
    },
  };
}
