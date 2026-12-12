import type { ButtonProps } from "./controls.js";
import type { DomChild } from "./dom.js";

export interface ProgressBarProps {
  size?: string;
  tone?: string;
  value?: number;
  label?: string;
  detail?: string;
}

export interface BadgeProps {
  tone?: string;
  text?: string;
}

export interface TagProps {
  status?: string;
  text?: string;
  title?: string;
}

export interface BannerProps {
  tone?: string;
  title?: string;
  message?: DomChild;
  details?: string;
  detailsLabel?: string;
  open?: boolean;
  actions?: ButtonProps[];
  onDismiss?: (e: MouseEvent) => void;
}

export interface EmptyStateProps {
  icon?: string;
  title?: string;
  help?: DomChild;
  action?: ButtonProps;
  tone?: string;
  compact?: boolean;
}

export interface SkeletonProps {
  columns?: number[];
  rows?: number;
  rowHeight?: number;
}

export interface ToastProps {
  tone?: string;
  title?: string;
  message?: DomChild;
  action?: Omit<ButtonProps, "onClick"> & { onClick?: () => void };
  timeout?: number;
}

// Feedback: ProgressBar, Badge, Tag (run status), Banner, EmptyState, Skeleton, Toast.

import { h, cx, clear, layer, copyText } from "./dom.js";
import { icon } from "./icons.js";
import { createButton, createIconButton, createSpinner } from "./controls.js";

/** Status vocabulary shared by Tag, Banner, Toast and StatusBar. */
export const STATUS = {
  running: { icon: "running", word: "Running" },
  completed: { icon: "success", word: "Completed" },
  failed: { icon: "error", word: "Failed" },
  cancelled: { icon: "cancelled", word: "Cancelled" },
  warning: { icon: "warning", word: "Warning" },
  info: { icon: "info", word: "Info" },
  pending: { icon: "pending", word: "Pending" },
};

/* ---------------------------------------------------------------- ProgressBar */

/**
 * createProgressBar({ value: 0..1 | null (indeterminate), label, detail, tone: "running"|"completed"|"failed"|"cancelled",
 *                     size: "sm" (2 px, no text) | "md" })
 * label sits left above the bar, detail right (for "step 412 of 1,000 · 38.2 steps/s · 14 s left").
 */
export function createProgressBar(props: ProgressBarProps = {}) {
  const p = { size: "md", tone: "running", ...props };
  const fill = h("div", { class: "ui-progress-fill" });
  const bar = h("div", { class: "ui-progress-bar", role: "progressbar" }, fill);
  const labelEl = h("span", { class: "ui-progress-label" });
  const detailEl = h("span", { class: "ui-progress-detail" });
  const text = h("div", { class: "ui-progress-text" }, labelEl, detailEl);
  const el = h("div", null, text, bar);
  function render() {
    const indet = p.value == null;
    el.className = cx("ui-progress", `ui-progress--${p.size}`, `is-${p.tone}`, { "is-indeterminate": indet });
    fill.style.width = indet ? "" : `${Math.max(0, Math.min(1, p.value)) * 100}%`;
    if (indet) bar.removeAttribute("aria-valuenow");
    else bar.setAttribute("aria-valuenow", String(Math.round(p.value * 100)));
    bar.setAttribute("aria-valuemin", "0");
    bar.setAttribute("aria-valuemax", "100");
    bar.setAttribute("aria-label", p.label ?? "Progress");
    labelEl.textContent = p.label ?? "";
    detailEl.textContent = p.detail ?? "";
    text.hidden = p.size === "sm" || (!p.label && !p.detail);
  }
  render();
  return {
    el,
    update(patch: ProgressBarProps) {
      Object.assign(p, patch);
      render();
    },
    destroy: () => el.remove(),
  };
}

/* ---------------------------------------------------------------- Badge, Tag */

/** createBadge({ text, tone: "neutral"|"accent"|"running"|"completed"|"failed"|"cancelled"|"warning" }) - a small count. */
export function createBadge(props: BadgeProps = {}) {
  const el = h("span");
  const update = (patch: BadgeProps) => {
    Object.assign(props, patch);
    el.className = cx("ui-badge", `ui-badge--${props.tone ?? "neutral"}`);
    el.textContent = props.text ?? "";
  };
  update({});
  return { el, update, destroy: () => el.remove() };
}

/**
 * createTag({ status: "running"|"completed"|"failed"|"cancelled"|"warning"|"info"|"pending", text?, title? })
 * Status always shows as a mark plus a word; text replaces the default word (e.g. "Failed (rc -3)").
 * Running shows a live pulse; cancelled means partial results.
 */
export function createTag(props: TagProps = {}) {
  const marker = h("span", { "aria-hidden": "true" });
  const label = h("span");
  const el = h("span", null, marker, label);
  const update = (patch: TagProps) => {
    Object.assign(props, patch);
    const st = props.status ?? "info";
    el.className = cx("ui-tag", `ui-tag--${st}`);
    el.title = props.title ?? "";
    marker.className = `ui-dot ui-dot--${st}`;
    const text = props.text ?? STATUS[st]?.word ?? st;
    if (label.textContent !== text) label.textContent = text;
  };
  update({});
  return { el, update, destroy: () => el.remove() };
}

/* ---------------------------------------------------------------- Banner */

/**
 * createBanner({ tone: "failed"|"warning"|"info"|"completed"|"cancelled", title, message,
 *                details (engine text, shown monospace in a disclosure), detailsLabel,
 *                actions: [{ label, onClick, variant }], onDismiss })
 */
export function createBanner(props: BannerProps = {}) {
  const p = { tone: "failed", detailsLabel: "Engine output", ...props };
  const el = h("div", { role: "alert" });
  let open = !!p.open;
  function render() {
    el.className = cx("ui-banner", `ui-banner--${p.tone}`);
    const detailsId = `ui-banner-d-${Math.random().toString(36).slice(2, 7)}`;
    const toggle =
      p.details &&
      h(
        "button",
        {
          type: "button",
          class: "ui-banner-toggle",
          "aria-expanded": String(open),
          "aria-controls": detailsId,
          onClick: () => {
            open = !open;
            render();
          },
        },
        icon(open ? "caret-down" : "caret-right"),
        h(
          "span",
          null,
          open ? `Hide ${p.detailsLabel.toLowerCase()}` : `Show ${p.detailsLabel.toLowerCase()}`,
        ),
      );
    const copyBtn = createIconButton({
      icon: "copy",
      label: "Copy engine output",
      size: "sm",
      onClick: () => copyText(p.details),
    });
    clear(
      el,
      h("span", { class: "ui-banner-icon" }, icon(STATUS[p.tone]?.icon ?? "info")),
      h(
        "div",
        { class: "ui-banner-main" },
        h("div", { class: "ui-banner-title" }, p.title),
        p.message && h("div", { class: "ui-banner-msg" }, p.message),
        toggle,
        p.details &&
          open &&
          h("div", { class: "ui-banner-details", id: detailsId }, h("pre", null, p.details), copyBtn.el),
      ),
      h(
        "div",
        { class: "ui-banner-actions" },
        (p.actions ?? []).map((a) => createButton({ size: "sm", variant: "default", ...a }).el),
        p.onDismiss && createIconButton({ icon: "x", label: "Dismiss", size: "sm", onClick: p.onDismiss }).el,
      ),
    );
  }
  render();
  return {
    el,
    update(patch: BannerProps) {
      Object.assign(p, patch);
      if ("open" in patch) open = !!patch.open;
      render();
    },
    destroy: () => el.remove(),
  };
}

/* ---------------------------------------------------------------- EmptyState */

/**
 * createEmptyState({ icon, title, help (one line), action: { label, onClick, icon, variant, shortcut },
 *                    tone: "neutral"|"failed"|"unavailable", compact })
 * Every panel's empty, error and not-available state. Say what to do next.
 */
export function createEmptyState(props: EmptyStateProps = {}) {
  const el = h("div");
  const update = (patch: EmptyStateProps) => {
    Object.assign(props, patch);
    el.className = cx("ui-empty", props.tone && `ui-empty--${props.tone}`, { "is-compact": props.compact });
    clear(
      el,
      props.icon && h("span", { class: "ui-empty-icon" }, icon(props.icon, { size: 24 })),
      h("div", { class: "ui-empty-title" }, props.title),
      props.help && h("div", { class: "ui-empty-help" }, props.help),
      props.action &&
        h("div", { class: "ui-empty-action" }, createButton({ variant: "default", ...props.action }).el),
    );
  };
  update({});
  return { el, update, destroy: () => el.remove() };
}

/* ---------------------------------------------------------------- Skeleton */

/** createSkeleton({ rows = 6, columns = [0.5, 0.2, 0.2] (fractions), rowHeight = 24 }) - loading placeholder rows. */
export function createSkeleton(props: SkeletonProps = {}) {
  const el = h("div", { class: "ui-skeleton", "aria-busy": "true", "aria-label": "Loading" });
  const update = (patch: SkeletonProps) => {
    Object.assign(props, patch);
    const cols = props.columns ?? [0.55, 0.18, 0.18];
    const n = props.rows ?? 6;
    el.style.setProperty("--sk-row", `${props.rowHeight ?? 24}px`);
    const rows = [];
    for (let i = 0; i < n; i++) {
      rows.push(
        h(
          "div",
          { class: "ui-skeleton-row" },
          cols.map((f, j) =>
            h("span", {
              class: "ui-skeleton-bar",
              style: { flex: `0 0 ${f * (j === 0 ? 1 - ((i * 7) % 5) * 0.06 : 1) * 100}%` },
            }),
          ),
        ),
      );
    }
    clear(el, rows);
  };
  update({});
  return { el, update, destroy: () => el.remove() };
}

/* ---------------------------------------------------------------- Toast */

let toastHost = null;

/**
 * showToast({ tone: "info"|"completed"|"failed"|"warning"|"cancelled"|"running", title, message,
 *             action: { label, onClick }, timeout = 5000 (0 = sticky; failures default to sticky) })
 *   -> { el, update(patch), destroy() }
 * Toasts stack bottom-right above the status bar. Hovering pauses the timer.
 */
export function showToast(props: ToastProps = {}) {
  const p = { tone: "info", ...props };
  p.timeout ??= p.tone === "failed" ? 0 : 5000;
  if (!toastHost?.isConnected) {
    toastHost = h("div", { class: "ui-toasts", role: "region", "aria-label": "Notifications" });
    layer(true).append(toastHost);
  }
  const el = h("div", { role: p.tone === "failed" ? "alert" : "status" });
  let timer = 0;
  const arm = () => {
    clearTimeout(timer);
    if (p.timeout > 0) timer = window.setTimeout(destroy, p.timeout);
  };
  el.addEventListener("pointerenter", () => clearTimeout(timer));
  el.addEventListener("pointerleave", arm);
  function render() {
    el.className = cx("ui-toast", `ui-toast--${p.tone}`);
    clear(
      el,
      h(
        "span",
        { class: "ui-toast-icon" },
        p.tone === "running" ? createSpinner({ size: 14 }).el : icon(STATUS[p.tone]?.icon ?? "info"),
      ),
      h(
        "div",
        { class: "ui-toast-main" },
        h("div", { class: "ui-toast-title" }, p.title),
        p.message && h("div", { class: "ui-toast-msg" }, p.message),
      ),
      p.action &&
        createButton({
          label: p.action.label,
          variant: "quiet",
          size: "sm",
          onClick: () => {
            p.action.onClick?.();
            destroy();
          },
        }).el,
      createIconButton({ icon: "x", label: "Dismiss", size: "sm", onClick: destroy }).el,
    );
  }
  function destroy() {
    clearTimeout(timer);
    el.classList.add("is-leaving");
    setTimeout(() => el.remove(), 120);
  }
  render();
  toastHost.append(el);
  arm();
  return {
    el,
    update(patch: ToastProps) {
      Object.assign(p, patch);
      render();
      if ("timeout" in patch) arm();
    },
    destroy,
  };
}
