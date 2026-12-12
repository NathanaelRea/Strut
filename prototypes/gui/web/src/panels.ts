import type { createApp } from "./state/app.js";

export type App = ReturnType<typeof createApp>;
export type Snapshot = ReturnType<App["getState"]>;
export type DockSlot = "left" | "right" | "bottom";
export interface Panel {
  id: string;
  feature: string;
  title: string;
  slot: DockSlot | "centre" | "under-centre" | "debug";
  mount(host: HTMLElement, app: App): void | (() => void);
  badge?(snapshot: Snapshot): { text?: string; tone?: string } | null;
}
