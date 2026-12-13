import type { RendererCallbacks } from "./types.js";
// The Renderer seam. Data goes in through methods; picks and field statistics come
// out through callbacks. Never reads app state. Implementations: webgl2 (preferred)
// and canvas2d (orthographic fallback with surface and member picking). It
// accepts every option below and ignores what it cannot draw.
import { createCanvas2dRenderer } from "./canvas2d.js";
import { createWebgl2Renderer } from "./webgl2.js";

/**
 * A canvas holds one context type for life. Replace it if WebGL2 setup fails.
 * @param {HTMLCanvasElement} canvas  sized by its parent element, which must be positioned
 * @param {RendererCallbacks} callbacks
 * @param {{ prefer?: "webgl2"|"canvas2d"|null }} [options]
 * Returns the active renderer and the canvas that receives viewport input.
 */
export function createRenderer(
  canvas: HTMLCanvasElement,
  callbacks: RendererCallbacks,
  { prefer = null }: { prefer?: string | null } = {},
) {
  if (prefer !== "canvas2d") {
    try {
      const r = createWebgl2Renderer(canvas, callbacks);
      if (r) return { renderer: r, canvas };
    } catch (e) {
      console.warn("WebGL2 renderer failed, using canvas2d:", e);
      const replacement = canvas.cloneNode(false) as HTMLCanvasElement;
      canvas.replaceWith(replacement);
      canvas = replacement;
    }
  }
  return { renderer: createCanvas2dRenderer(canvas, callbacks), canvas };
}
