// The Renderer seam. Data goes in through methods; picks and field statistics come
// out through callbacks. Never reads app state. Implementations: webgl2 (preferred)
// and canvas2d (fallback: magnitude colours, node picks, orthographic camera; it
// accepts every option below and ignores what it cannot draw).
import { createCanvas2dRenderer } from "./canvas2d.js";
import { createWebgl2Renderer } from "./webgl2.js";

/**
 * @typedef {import("../contract.js").Geometry} Geometry
 * @typedef {{ kind: "node"|"element", tag: number }} Pick
 *
 * @typedef {Object} FrameInput
 * @property {Float32Array|number[]|null} disp  3N in nodeIds order; null draws the undeformed model
 * @property {number} scale         deformation scale factor
 * @property {number} [colorMax]    legacy: top of a magnitude ramp (canvas2d)
 * @property {"magnitude"|"x"|"y"|"z"|"scalar"} [component]  coloured quantity; x, y, z are signed
 *   and use a diverging ramp centred on zero; "scalar" colours by `scalar`   (added in phase 2)
 * @property {[number, number]|null} [range]  colour range; null = this field's own range
 *   ([0, max] for magnitude and scalar, symmetric about 0 for components)   (phase 2)
 * @property {Float32Array|null} [scalar]  N per-node values for component "scalar" (envelope) (phase 2)
 * @property {"frame"|"mode"|"envelope"|"none"} [source]  envelope draws on the undeformed shape (phase 2)
 * @property {boolean} [animate]    oscillate the deformation (mode shapes)   (phase 2)
 *
 * @typedef {Object} RenderOptions
 * @property {Array<{x:number,y:number,w:number,h:number}>} [occupied] floating controls, in canvas CSS pixels
 * @property {Record<string, true>} hiddenTypes  element types not drawn
 * @property {Map<number,string>|null} [categories]  element tags and their assigned CSS colours
 * @property {Iterable<number>|null} [groupHover]  group members highlighted by a panel
 * @property {{axis:number,coord?:number,elements:number[],nodes:number[],name:string}|null} [cut]  active saved cut
 * @property {object|null} [engineering]  indexed member, support and scalar resources plus display settings
 * @property {Set<number>|null} hiddenElements   element tags not drawn (phase 2)
 * @property {Set<number>|null} isolatedElements when non-empty, only these element tags are drawn (phase 2)
 * @property {{nodes: Set<number>, elements: Set<number>}|null} selection  highlighted, labelled (phase 2)
 * @property {Pick|null} hover                   lighter highlight (phase 2)
 * @property {"wireframe"|"shaded"|"both"} style (phase 2)
 * @property {boolean} nodes, nodeLabels, elementLabels, supports, masses, constraints, undeformed, cube, markers
 *   display toggles; labels show everything on screen once the count is small enough (phase 2)
 * @property {"perspective"|"orthographic"} projection  2D models always draw orthographic (phase 2)
 * @property {{enabled: boolean, axis: "x"|"y"|"z", position: number, flip: boolean}} clip  section cut in
 *   world coordinates; keeps the side below `position` (above when flipped) (phase 2)
 * @property {boolean} boxTool                  left drag draws a selection box instead of orbiting (phase 2)
 * @property {(v: number) => string} format     number format for the min and max markers (phase 2)
 * @property {number|null} selectedNode          legacy single-node highlight
 * @property {boolean} showUndeformed            legacy alias of undeformed
 *
 * @typedef {Object} FieldStats  what is coloured and its extremes over visible nodes (phase 2)
 * @property {string} component
 * @property {boolean} diverging
 * @property {number} lo   bottom of the colour range
 * @property {number} hi   top of the colour range
 * @property {number} min
 * @property {number} max
 * @property {number} minTag  node tag where min occurs
 * @property {number} maxTag
 * @property {string[]} ramp  CSS colours, low to high
 *
 * @typedef {Object} Renderer
 * @property {(g: Geometry|null, info?: {ndf?: number}) => void} setGeometry  a new model refits the camera
 * @property {(f: FrameInput) => void} setFrame
 * @property {(o: Partial<RenderOptions>) => void} setOptions
 * @property {(preset?: "front"|"back"|"left"|"right"|"top"|"bottom"|"iso", o?: {animate?: boolean}) => void} fit
 *   optional standard view, then fit everything (eased unless animate is false)
 * @property {(name: string, o?: {animate?: boolean}) => void} view  standard view and fit (phase 2)
 * @property {(s?: {nodes?: Iterable<number>, elements?: Iterable<number>}, o?: {animate?: boolean}) => void} fitTags
 *   frame these nodes and elements; defaults to the selection (phase 2)
 * @property {(x: number, y: number) => Promise<Pick|null>} pickAt  CSS px in the canvas (phase 2)
 * @property {(tag: number) => number|null} valueAt  coloured quantity at a node, for tooltips (phase 2)
 * @property {(p: Pick) => object|null} describe  coordinates, fixity, element type and nodes (phase 2)
 * @property {() => HTMLCanvasElement} exportCanvas  the current view with overlays at canvas resolution (phase 2)
 * @property {() => {sequential: string[], diverging: string[]}} palette  ramp colours (phase 2)
 * @property {(o: {position?: number[], target?: number[], zoom?: number, zoomFactor?: number}) => void} [setCamera] set a static WebGL camera pose
 * @property {() => object} camera  camera state, for tests (phase 2)
 * @property {() => void} refreshTheme  re-read colours from CSS custom properties
 * @property {() => void} destroy
 * @property {"webgl2"|"canvas2d"} kind  which implementation is drawing
 * @property {() => RenderStats} stats   timings of the last prepare, upload, draw and pick
 * @property {() => Promise<Measure|null>} measure  debug: draw now and time it
 * @property {(x: number, y: number, o?: {stale?: boolean}) => Promise<object|null>} measurePick
 *   debug: time one hover pick (phase 2)
 *
 * @typedef {{ kind: string, prepareMs: number, uploadMs: number, firstDrawMs: number,
 *             lastDrawMs: number, drawCalls: number }} RenderStats
 * @typedef {{ jsMs: number, syncMs: number, gpuMs: number|null, drawCalls: number }} Measure
 *   jsMs: draw call time on the CPU; syncMs: until a 1-pixel readPixels returns;
 *   gpuMs: EXT_disjoint_timer_query_webgl2 result, null when unavailable
 *
 * @typedef {Object} RendererCallbacks
 * @property {(pick: Pick|null, mode: "replace"|"add"|"toggle") => void} onPick  click on or off an item
 *   (canvas2d reports nodes only)
 * @property {(tag:number, side:"min"|"max") => void} [onExtreme] select a labelled extreme and seek its history
 * @property {(picks: Pick[], mode: "replace"|"add"|"toggle", info: {crossing: boolean}) => void} [onBoxSelect]
 *   drag left to right selects items wholly inside, right to left anything touched (phase 2)
 * @property {(pick: Pick|null) => void} [onHover]  pointer over an item (phase 2)
 * @property {(point: {x: number, y: number, z: number}|null) => void} [onPointer]  model coordinates under the
 *   cursor: a node's own coordinates, the point on an element, or the drawing plane of a 2D model;
 *   null over empty 3D space or when the pointer leaves (webgl2 only)
 * @property {(pick: Pick|null, event: MouseEvent) => void} [onContextMenu]  right click (phase 2)
 * @property {(stats: object|null) => void} [onDiagramStats]  signed governing station, global frame and drawing scale
 * @property {(stats: object|null) => void} [onScalarStats]  contour range, element extrema and frames
 * @property {(points: Array<{x:number,y:number}>) => void} [onAnchors] projected governing anchors in canvas CSS pixels
 * @property {(stats: FieldStats|null) => void} [onFieldStats]  after each field change (phase 2)
 * @property {(l: {shown: number, tooMany: boolean}|null) => void} [onLabels]  automatic tags placed, or too many
 *   on screen to read (phase 2)
 */

/**
 * A canvas holds one context type for life, so WebGL2 support is probed on a
 * scratch canvas before the real one is touched.
 * @param {HTMLCanvasElement} canvas  sized by its parent element, which must be positioned
 * @param {RendererCallbacks} callbacks
 * @param {{ prefer?: "webgl2"|"canvas2d"|null }} [options]
 * @returns {Renderer}
 */
export function createRenderer(canvas, callbacks, { prefer = null } = {}) {
  if (prefer !== "canvas2d" && webgl2Available()) {
    try {
      const r = createWebgl2Renderer(canvas, callbacks);
      if (r) return r;
    } catch (e) {
      console.warn("WebGL2 renderer failed, using canvas2d:", e);
    }
  }
  return createCanvas2dRenderer(canvas, callbacks);
}

function webgl2Available() {
  const gl = document.createElement("canvas").getContext("webgl2");
  if (!gl) return false;
  gl.getExtension("WEBGL_lose_context")?.loseContext(); // free the probe now
  return true;
}
