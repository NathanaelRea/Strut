/// <reference types="vite/client" />

// Vite bundles these sources into the GUI. No shader files are fetched at runtime.
import clip from "./shaders/clip.glsl?raw";
import surface from "./shaders/surface.glsl?raw";
import meshVertex from "./shaders/mesh.vert.glsl?raw";
import meshFragment from "./shaders/mesh.frag.glsl?raw";
import pointVertex from "./shaders/point.vert.glsl?raw";
import pointFragment from "./shaders/point.frag.glsl?raw";
import idVertex from "./shaders/id.vert.glsl?raw";
import idFragment from "./shaders/id.frag.glsl?raw";
import solidVertex from "./shaders/solid.vert.glsl?raw";
import solidFragment from "./shaders/solid.frag.glsl?raw";
import diagramVertex from "./shaders/diagram.vert.glsl?raw";
import diagramFragment from "./shaders/diagram.frag.glsl?raw";
import peakVertex from "./shaders/diagram-peak.vert.glsl?raw";
import peakFragment from "./shaders/diagram-peak.frag.glsl?raw";
import contourVertex from "./shaders/element-contour.vert.glsl?raw";
import contourFragment from "./shaders/element-contour.frag.glsl?raw";

export const SHADE = { FLAT: 0, LIT: 1, STUDIO: 2, RECEDE: 3 } as const;
const modes = Object.entries(SHADE)
  .map(([name, value]) => `#define ${name} ${value}`)
  .join("\n");

function fragment(source: string) {
  return source
    .replace('#include "clip.glsl"', clip)
    .replace('#include "surface.glsl"', modes + "\n" + surface);
}

function smooth(source: string) {
  // GLSL requires #version to stay first.
  return source.replace("\n", "\n#define SMOOTH_CONTOUR\n");
}

export const MESH = [meshVertex, fragment(meshFragment)] as const;
export const POINT = [pointVertex, fragment(pointFragment)] as const;
export const ID = [idVertex, fragment(idFragment)] as const;
export const SOLID = [solidVertex, fragment(solidFragment)] as const;
export const SOLID_ID = [solidVertex, ID[1]] as const;
export const DIAGRAM = [diagramVertex, diagramFragment] as const;
export const DIAGRAM_PEAK = [peakVertex, peakFragment] as const;
export const ELEMENT_CONTOUR = [contourVertex, contourFragment] as const;
export const ELEMENT_CONTOUR_SMOOTH = [smooth(contourVertex), smooth(contourFragment)] as const;
