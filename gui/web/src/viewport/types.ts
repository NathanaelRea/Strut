export type Pick = { kind: "node" | "element"; tag: number };
type SelectionMode = "replace" | "add" | "toggle";
export interface RendererCallbacks {
  onPick?(pick: Pick | null, mode: SelectionMode): void;
  onExtreme?(tag: number, side: "min" | "max"): void;
  onBoxSelect?(picks: Pick[], mode: SelectionMode, info: { crossing: boolean }): void;
  onHover?(pick: Pick | null): void;
  onPointer?(point: { x: number; y: number; z: number } | null): void;
  onContextMenu?(pick: Pick | null, event: MouseEvent): void;
  onDiagramStats?(stats: object | null): void;
  onScalarStats?(stats: object | null): void;
  onAnchors?(points: { x: number; y: number }[]): void;
  onFieldStats?(
    stats: {
      component: string;
      diverging: boolean;
      lo: number;
      hi: number;
      min: number;
      max: number;
      minTag: number;
      maxTag: number;
      ramp: string[];
    } | null,
  ): void;
  onLabels?(labels: { shown: number; tooMany: boolean; count?: number } | null): void;
}
export interface FrameInput {
  disp: Float32Array | number[] | null;
  scale: number;
  colorMax?: number;
  component?: string;
  range?: [number, number] | null;
  scalar?: Float32Array | null;
  source?: "frame" | "mode" | "envelope" | "none";
  animate?: boolean;
  signedScalar?: boolean;
}
export interface Visibility {
  hiddenTypes?: Record<string, boolean>;
  hiddenElements?: ReadonlySet<number>;
  isolatedElements?: ReadonlySet<number>;
}
interface EngineeringOverlay {
  diagram?: {
    layout: { byId: ReadonlyMap<number, { offset: number; components: string[] }> };
    axes(tag: number): number[][];
    values?: Float32Array;
    envelope?: { min: Float32Array; max: Float32Array };
  };
  settings: { component: string };
  diagramField?: object;
  scalarKind?: string;
  scalar?: object;
  selectedExtreme?: { station: number; value: number };
  reactions?: object;
  units: { length: string; force: string };
  firstFrame: number;
  allReactionLabels?: boolean;
  momentUnit?: string;
}
export interface OverlayOptions {
  occupied?: { x: number; y: number; w: number; h: number }[];
  categories?: ReadonlyMap<number, string>;
  groupHover?: Iterable<number>;
  cut?: {
    axis: number;
    coord?: number;
    elements: number[];
    nodes: number[];
    name: string;
    /** A general plane clipped to the model box, in model coordinates; drawn instead of axis/coord. */
    outline?: number[][];
    /** Unit normal of a general plane: an arrow marks the kept side. */
    normal?: number[];
    /** Interior points where the plane crosses members, in model coordinates. */
    crossings?: number[][];
    /** Crossed elements the cut cannot integrate, drawn as warnings. */
    rejected?: number[][];
  };
  engineering?: EngineeringOverlay;
}
