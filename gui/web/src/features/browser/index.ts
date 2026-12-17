import type { Feature } from "../registry.js";
import type { Element, Geometry, ModelSummary, Group, Level } from "../../contract.js";
// Model browser: the model's vital signs, find by tag, and a virtualised tree of nodes, elements by
// type, sections, materials, transformations, supports by fixity, constraints, masses and model
// checks. Visibility (hide, isolate, show all) and selection go through the shared state, so the
// viewport, the inspector and the tables follow.
import * as ui from "../../ui/index.js";
import { cleanProfile, createFibreView } from "../../ui/fibre.js";
import { definitionSummary } from "./definitions.js";
import { displayGeometry } from "../../state/app.js";
import { bounds, typeCounts, nodeIndex, elementIndex, nodeElements } from "../../state/derived.js";
import {
  ID,
  Lazy,
  bucketed,
  fixityGroups,
  fixityName,
  dofName,
  fixedByNode,
  massInfo,
  elementsOfType,
  typeIcon,
  basicChecks,
  parseFind,
  resolveFind,
  ancestorsOf,
} from "./model.js";
import {
  createHealthPanel,
  healthInputs,
  cachedHealth,
  computeHealth,
  latestHealth,
} from "./health-panel.js";
import { BASIC_CHECKS_DEFER_MS, HEALTH_DEBOUNCE_MS } from "../../tuning.js";

const DEFAULT_EXPANDED = ["g:selection"];
const EMPTY = new Set<number>();

type ScopeEntry = (Group | Level) & { parent?: string; kind?: string; z?: number };

/** Frame the selection with the viewport's own command ("viewport.fit" fits the selection when there is one). */
function fitSelection(app) {
  if (!app.getState().commands.has("viewport.fit")) return false;
  void app.runCommand("viewport.fit");
  return true;
}

/** Subscribe to a tuple of values, calling back when any element changes identity. */
function watch(app, select, callback) {
  let previous;
  return app.select(
    (s) => {
      const next = select(s);
      if (!previous || next.some((v, i) => !Object.is(v, previous[i]))) previous = next;
      return previous;
    },
    (_, snapshot) => callback(snapshot),
  );
}

function pickOf(id) {
  const k = id.slice(0, 2),
    tag = Number(id.slice(2));
  if (k === "N:") return { kind: "node", tag };
  if (k === "E:") return { kind: "element", tag };
  if (k === "n:" || k === "s:" || k === "m:") return { kind: "node", tag };
  if (k === "e:") return { kind: "element", tag };
  return null;
}

function mount(root, app) {
  const d = ui.disposer();
  const cleanups = [];
  root.classList.add("browser");

  // ---- Shared row context. Item rows read it through getters so a repaint picks up changes.
  const ctx = {
    g: null as Geometry | null,
    summary: null as ModelSummary | null,
    ndm: 3,
    digits: 4,
    view: app.getState().view,
    sel: { nodes: EMPTY, elements: EMPTY },
    groupSel: new Map(),
    fixed: new Map(),
    mass: null,
  };
  const fmt = (v) => ui.formatNumber(v, { digits: ctx.digits });

  class NodeRow {
    readonly id: string;
    constructor(
      readonly tag: number,
      prefix: string,
      readonly extra?: "mass",
    ) {
      this.id = prefix + tag;
    }
    get label() {
      return String(this.tag);
    }
    get icon() {
      return ctx.fixed.has(this.tag) ? "support" : "node";
    }
    get detail() {
      if (this.extra === "mass") {
        const i = ctx.mass?.byNode.get(this.tag),
          v = ctx.g.masses.values;
        return i == null ? null : [v[3 * i], v[3 * i + 1], v[3 * i + 2]].map(fmt).join(", ");
      }
      const i = nodeIndex(ctx.g).get(this.tag);
      if (i == null) return "missing";
      const c = ctx.g.coords;
      return Array.from({ length: Math.max(ctx.ndm, 1) }, (_, k) => fmt(c[3 * i + k])).join(", ");
    }
  }
  const hiddenElement = (tag, type) => {
    const v = ctx.view;
    return (
      !!v.hiddenTypes[type] ||
      v.hiddenElements.has(tag) ||
      (v.isolatedElements.size > 0 && !v.isolatedElements.has(tag))
    );
  };
  class ElementRow {
    readonly id: string;
    constructor(readonly e: Element) {
      this.id = ID.element(e.id);
    }
    get label() {
      return String(this.e.id);
    }
    get icon() {
      return typeIcon(this.e.type);
    }
    get detail() {
      const n = this.e.nodes;
      return n.length <= 4 ? n.join("  ") : n.slice(0, 3).join("  ") + `  … ${n.length} nodes`;
    }
    get muted() {
      return hiddenElement(this.e.id, this.e.type);
    }
  }
  // Container rows show how much of the selection sits inside them while collapsed.
  const withSel = (row) => {
    const base = row.detail;
    Object.defineProperty(row, "detail", {
      get: () => {
        const k = ctx.groupSel.get(row.id);
        return k ? (base ? base + " · " : "") + ui.formatInt(k) + " selected" : base;
      },
    });
    return row;
  };

  // ---- Structural groups, built once per geometry.
  const structural = new WeakMap();
  function structureOf(g) {
    if (structural.has(g)) return structural.get(g);
    const nodes = withSel({
      id: "g:nodes",
      label: "Nodes",
      icon: "node",
      count: g.nodeIds.length,
      children: bucketed("nodes", g.nodeIds, (t) => new NodeRow(t, "n:"), ""),
    });
    if (nodes.children.n !== g.nodeIds.length) for (const b of nodes.children) withSel(b);
    const types = typeCounts(g).map(([type, count]) => {
      const row = withSel({
        id: "g:type:" + type,
        type,
        label: type,
        icon: typeIcon(type),
        count,
        get muted() {
          return !!ctx.view.hiddenTypes[type];
        },
        children: bucketed(
          "type:" + type,
          () => elementsOfType(g, type),
          (tag) => new ElementRow(g.elements[elementIndex(g).get(tag)]),
        ),
      });
      if (count > 2000) for (const b of row.children) withSel(b);
      return row;
    });
    const elements = withSel({
      id: "g:elements",
      label: "Elements",
      icon: "element",
      count: g.elements.length,
      children: types,
    });
    const fixity = fixityGroups(g);
    const ndf = () => ctx.summary?.ndf ?? null;
    const supports = {
      id: "g:supports",
      label: "Supports",
      icon: "support",
      count: g.fixed.length || undefined,
      detail: g.fixed.length ? null : "none",
      muted: !g.fixed.length,
      children: fixity.map((f) => ({
        id: "g:fix:" + f.key,
        label: fixityName(g.ndm, f.dofs, ndf()),
        icon: "support",
        detail: f.dofs.map((dof) => dofName(g.ndm, dof)).join(" "),
        count: f.tags.length,
        tags: f.tags,
        children: bucketed("fix:" + f.key, f.tags, (t) => new NodeRow(t, "s:")),
      })),
    };
    let constraints;
    if (!g.constraints)
      constraints = {
        id: "g:constraints",
        label: "Constraints",
        icon: "constraint",
        detail: "not available with this engine",
        muted: true,
      };
    else {
      const byType = new Map();
      g.constraints.forEach((c, i) => {
        if (!byType.has(c.type)) byType.set(c.type, []);
        byType.get(c.type).push([c, i]);
      });
      constraints = {
        id: "g:constraints",
        label: "Constraints",
        icon: "constraint",
        count: g.constraints.length || undefined,
        detail: g.constraints.length ? null : "none",
        muted: !g.constraints.length,
        children: [...byType].map(([type, list]) => ({
          id: "g:con:" + type,
          label: type,
          icon: "constraint",
          count: list.length,
          children: new Lazy(list.length, () =>
            list.map(([c, i]) => ({
              id: "c:" + i,
              label: `Retained ${c.retained}`,
              icon: "constraint",
              detail: `${ui.formatInt(c.constrained.length)} constrained`,
              tags: [c.retained, ...c.constrained],
            })),
          ),
        })),
      };
    }
    let masses;
    const mi = massInfo(g);
    if (!mi)
      masses = {
        id: "g:masses",
        label: "Masses",
        icon: "mass",
        detail: "not available with this engine",
        muted: true,
      };
    else
      masses = {
        id: "g:masses",
        label: "Masses",
        icon: "mass",
        count: mi.count || undefined,
        detail: mi.count ? null : "none",
        muted: !mi.count,
        tags: g.masses.nodes,
        children: bucketed("mass", g.masses.nodes, (t) => new NodeRow(t, "m:", "mass")),
      };
    const out = { nodes, elements, supports, constraints, masses };
    structural.set(g, out);
    return out;
  }

  // ---- Property groups from the properties resource.
  function propertyGroups(res) {
    const make = (key, label, icon) => {
      const id = "g:" + key;
      if (res.status === "ready") {
        const list = res.data?.[key] ?? [];
        return {
          id,
          label,
          icon,
          count: list.length || undefined,
          muted: !list.length,
          detail: list.length ? null : "none",
          children: list.map((p) => ({
            id: `p:${key}:${p.kind ?? ""}:${p.tag}`,
            label: `${p.tag} · ${p.type}`,
            icon,
            prop: p,
            group: key,
            detail: p.fiberCount != null ? `${ui.formatInt(p.fiberCount)} fibres` : (p.kind ?? null),
          })),
        };
      }
      if (res.status === "loading") return { id, label, icon, detail: "loading…", muted: true };
      if (res.status === "error" && !res.unsupported)
        return { id, label, icon, detail: "failed to load", tone: "failed" };
      return { id, label, icon, detail: "not available with this engine", muted: true };
    };
    return [
      make("sections", "Sections", "section"),
      make("materials", "Materials", "material"),
      make("transforms", "Transformations", "transform"),
    ];
  }

  // ---- Checks: the engine's own, or basic ones computed from the geometry.
  let basic = null,
    basicFor = null;
  function checkList(s, g) {
    const res = s.model.checks;
    if (res.status === "ready" && Array.isArray(res.data)) return { list: res.data, source: "engine" };
    if (res.status === "loading" || res.status === "idle") return { list: null, source: "loading" };
    return {
      list: basicFor === g ? basic : null,
      source: "basic",
      error: !res.unsupported ? res.error : null,
    };
  }
  // ---- DOM.
  const vitals = ui.createPropertyGrid({
    sections: [],
    labelWidth: "40%",
    onToggle: (_, collapsed) =>
      app.setLayout({ browser: { ...app.getState().layout.browser, vitals: collapsed } }),
  });
  const modelName = ui.h("strong", { class: "browser-model-name" });
  const vitalsEl = ui.h("div", { class: "browser-vitals" }, vitals.el);
  const findHint = ui.h("div", { class: "browser-find-hint", "aria-live": "polite" });
  const find = ui.createSearchField({
    placeholder: "Find node or element by tag",
    width: "100%",
    shortcut: "Mod+F",
    label: "Find node or element by tag",
    onInput: (v) => previewFind(v),
    onChange: (v) => commitFind(v),
    onClear: () => previewFind(""),
  });
  // The search field consumes Escape while it has text. A second Escape
  // returns to keyboard navigation and restores single-key shortcuts.
  d.on(find.input, "keydown", (event) => {
    if (event.key === "Escape" && !event.defaultPrevented && !event.isComposing) {
      event.preventDefault();
      tree.focus();
    }
  });
  const findEl = ui.h("div", { class: "browser-find" }, find.el);
  const visText = ui.h("span", { class: "browser-vis-text" });
  const visBtn = ui.createButton({
    label: "Show all",
    icon: "eye",
    size: "sm",
    variant: "quiet",
    onClick: () => showAll(),
  });
  const visEl = ui.h(
    "div",
    { class: "browser-vis", hidden: true, role: "status" },
    ui.icon("eye-off"),
    visText,
    visBtn.el,
  );
  const treeHost = ui.h("div", { class: "browser-tree" });
  const details = ui.h("section", { class: "browser-details", "aria-label": "Definition preview" });
  const stateHost = ui.h("div", { class: "browser-state" });
  const checksEl = ui.h("div", { class: "browser-checks" });
  const health = createHealthPanel(app, {
    locate: (item) => {
      const picks = checkPicks(item);
      if (!picks.length) return;
      selectPicks(picks);
      fitSelection(app);
    },
  });
  checksEl.append(health.summary, health.body);
  const status = ui.h("div", { class: "browser-status" }, visEl, findHint, modelName);
  const navigation = ui.h("div", { class: "browser-navigation" }, findEl, treeHost, status);
  const split = ui.createSplitPane({
    direction: "vertical",
    fixed: "end",
    start: navigation,
    end: details,
    label: "Resize definition preview",
    size: 328,
    min: 60,
    minOther: 164,
    max: 0.55,
  });
  cleanups.push(() => split.destroy());

  const pages = { tree: split.el, overview: vitalsEl, health: checksEl };
  type Page = keyof typeof pages;
  const switcher = ui.createSegmented<Page>({
    label: "Model view",
    value: "tree",
    size: "sm",
    options: [
      { value: "tree", label: "Tree" },
      { value: "overview", label: "Overview" },
      { value: "health", label: "Health" },
    ],
    onChange: displayPage,
  });
  function displayPage(page: Page) {
    // Keep inactive views sized so the split and virtual tree retain their scroll geometry.
    for (const [key, panel] of Object.entries(pages)) panel.inert = key !== page;
  }
  function openPage(page: Page) {
    if (!pages[page].inert) return;
    switcher.update({ value: page });
    displayPage(page);
  }
  displayPage("tree");
  const workspace = ui.h("div", { class: "browser-workspace" }, switcher.el, ...Object.values(pages));
  root.append(workspace, stateHost);

  let roots = [];
  let echo = null; // tree ids the user just clicked, kept highlighted after the state round trip
  const tree = ui.createTree({
    roots,
    expanded: DEFAULT_EXPANDED,
    label: "Model",
    multi: true,
    linked: true,
    trailing: (n) => trailing(n),
    tooltip: (n) => rowTip(n),
    onHover: (n) => {
      const pick = n ? pickOf(n.id) : null;
      const key = pick ? pick.kind + pick.tag : null;
      if (key === hovered) return;
      hovered = key;
      app.setHover(pick);
    },
    onSelect: (ids, node, { navigated }) => onTreeSelect(ids, node, navigated),
    expandOnClick: (node) => !node.orgGroup && !node.level && !node.tags && !node.check && !pickOf(node.id),
    onActivate: (node) => activate(node),
    onToggle: (n) => {
      autoOpened.delete(n.id);
    },
    onAction: (id, node) => action(id, node),
    onContextMenu: (node, ev) => contextMenu(node, ev),
  });
  treeHost.append(tree.el);
  cleanups.push(() => tree.destroy());
  // A run of arrow steps through the tree is one history entry: Previous returns to where it began.
  tree.el.addEventListener("focusout", () => (navRun = false));

  // ---- Trailing actions and visibility.
  function trailing(n) {
    if (n.prop?.source) return [{ id: "source", icon: "file-code", label: sourceLabel(n.prop.source) }];
    if (n.orgGroup)
      return [
        {
          id: "visibility",
          icon: n.muted ? "eye-off" : "eye",
          label: n.muted ? "Show group" : "Hide group",
          always: n.muted,
        },
        { id: "isolation", icon: "isolate", label: "Toggle group isolation" },
      ];
    if (n.id === "g:groups")
      return [
        { id: "colour", icon: "palette", label: "Colour by group", always: true },
        { id: "create", icon: "plus", label: "Group current selection" },
      ];
    if (n.type && n.id.startsWith("g:type:")) {
      const hidden = !!ctx.view.hiddenTypes[n.type];
      return [
        {
          id: "vis",
          icon: hidden ? "eye-off" : "eye",
          label: hidden ? "Show " + n.type : "Hide " + n.type,
          always: hidden,
        },
        { id: "iso", icon: "isolate", label: "Isolate " + n.type },
      ];
    }
    if (n instanceof ElementRow) {
      const own = ctx.view.hiddenElements.has(n.e.id);
      return own
        ? [{ id: "show", icon: "eye-off", label: "Show element " + n.e.id, always: true }]
        : [{ id: "hide", icon: "eye", label: "Hide element " + n.e.id }];
    }
    if (n.check && (n.check.nodes?.length ?? 0) + (n.check.elements?.length ?? 0))
      return [{ id: "jump", icon: "target", label: "Select and fit", always: true }];
    return [];
  }
  const setVisibility = (patch) => app.setView(patch);
  function showAll() {
    for (const id of app.getState().organization.hidden) app.setGroupVisible(id, true);
    if (app.getState().organization.isolated) app.isolateGroup(null);
    setVisibility({ hiddenTypes: {}, hiddenElements: new Set(), isolatedElements: new Set() });
  }
  function hideElements(tags, hide = true) {
    const next = new Set(ctx.view.hiddenElements);
    for (const t of tags) hide ? next.add(t) : next.delete(t);
    setVisibility({ hiddenElements: next });
  }
  function isolateElements(tags) {
    setVisibility({ isolatedElements: new Set(tags), hiddenElements: new Set(), hiddenTypes: {} });
  }
  function isolateType(type) {
    const hiddenTypes = {};
    for (const [t] of typeCounts(ctx.g)) if (t !== type) hiddenTypes[t] = true;
    setVisibility({ hiddenTypes, isolatedElements: new Set() });
  }
  const connected = (tags) => {
    const adj = nodeElements(ctx.g),
      out = new Set();
    for (const t of tags) for (const e of adj.get(t) ?? []) out.add(e);
    return [...out];
  };
  function nameGroup(group?: Group) {
    const field = ui.createTextField({ value: group?.name ?? "", placeholder: "Group name" });
    const dialog = ui.createDialog({
      title: group ? "Rename group" : "Group current selection",
      body: field,
      actions: [
        { label: "Cancel" },
        {
          label: group ? "Rename" : "Create",
          onClick(close) {
            if (!field.input.value.trim()) return;
            if (group) app.renameGroup(group.id, field.input.value);
            else app.createGroup(field.input.value);
            close();
          },
        },
      ],
      onClose: () => dialog.destroy(),
    });
    dialog.open();
  }
  function action(id, n?) {
    if (id === "source") return activate(n);
    if (id === "colour") return app.setView({ colorMode: "group", viewportScalar: null });
    if (id === "create") return nameGroup();
    if (id === "visibility") return app.setGroupVisible(n.orgGroup.id, n.muted);
    if (id === "isolation")
      return app.isolateGroup(app.getState().organization.isolated === n.orgGroup.id ? null : n.orgGroup.id);
    if (id === "vis") app.toggleType(n.type);
    else if (id === "iso") isolateType(n.type);
    else if (id === "hide") hideElements([n.e.id]);
    else if (id === "show") hideElements([n.e.id], false);
    else if (id === "jump") jump(n.check);
  }

  // ---- Selection: tree to state, state to tree.
  function picksOfRow(n) {
    const p = pickOf(n.id);
    if (p) return [p];
    if (n.check) return checkPicks(n.check);
    if (n.tags) return n.tags.map((tag) => ({ kind: "node", tag }));
    return [];
  }
  const checkPicks = (c) => [
    ...(c.nodes ?? []).map((tag) => ({ kind: "node", tag })),
    ...(c.elements ?? []).map((tag) => ({ kind: "element", tag })),
  ];
  function onTreeSelect(ids, node, navigated = false) {
    if (!navigated) navRun = false;
    if (node?.orgGroup || node?.level) {
      const item = node.orgGroup ?? node.level,
        kind = node.orgGroup ? "element" : "node";
      echo = [node.id];
      selectPicks(
        Array.from(app.groupMembership(item)[kind + "s"], (tag) => ({ kind, tag })),
        navigated,
      );
      tree.expand("g:selection", false);
      groupCursor = node.orgGroup?.id;
      groupSelection = app.getState().selection.elements;
      tree.scrollTo(node.id, "nearest");
      return;
    }
    const picks = [];
    let prop = null;
    for (const id of ids) {
      const p = pickOf(id);
      if (p) picks.push(p);
      else if (id.startsWith("k:") && node?.id === id && node.check) picks.push(...checkPicks(node.check));
      else if (id.startsWith("c:") && node?.id === id)
        picks.push(...node.tags.map((tag) => ({ kind: "node", tag })));
      if (id.startsWith("p:") && node?.id === id) prop = node;
    }
    showDetails(prop);
    if (!picks.length) return;
    echo = ids.filter((id) => !pickOf(id));
    selectPicks(picks, navigated);
    if (node?.check) fitSelection(app);
  }
  function sourceLabel({ path, line }) {
    return "Go to definition · " + path.split(/[\\/]/).pop() + ":" + line;
  }
  function activate(node) {
    if (node.prop) {
      if (node.prop.source) app.revealSource(node.prop.source);
      else ui.showToast({ tone: "info", title: "Source location unavailable for " + node.label });
      return;
    }
    if (node.children?.length) {
      tree.expand(node.id, !tree.expanded().includes(node.id));
      return;
    }
    const picks = picksOfRow(node);
    if (!picks.length) return;
    selectPicks(picks);
    fitSelection(app);
  }
  function jump(check) {
    const picks = checkPicks(check);
    if (!picks.length) return;
    selectPicks(picks);
    fitSelection(app);
  }

  // Selections made here are not echoed back as reveals.
  let internal = false,
    groupCursor = null,
    groupSelection = null,
    navRun = false; // the current selection came from a run of arrow steps, already in history
  function selectPicks(picks, navigated = false) {
    const before = app.getState().selection;
    internal = true;
    try {
      app.setSelection(picks, "replace", { history: navigated && navRun ? "amend" : "push" });
    } finally {
      internal = false;
    }
    navRun = navigated && (navRun || app.getState().selection !== before);
  }
  // Groups opened only to reveal an outside selection close again when the next one moves on.
  let autoOpened = new Set<string>();
  function autoReveal(pick, align = "nearest") {
    if (largeGroup(pick, ctx.g)) {
      for (const id of [...autoOpened].reverse()) tree.expand(id, false);
      autoOpened.clear();
      tree.expand("g:selection", true);
      tree.scrollTo((pick.kind === "node" ? "N:" : "E:") + pick.tag, "nearest");
      return;
    }
    const chain = ancestorsOf(ctx.g, pick);
    if (!chain) return;
    const keep = new Set(chain);
    for (const id of [...autoOpened].reverse()) if (!keep.has(id)) tree.expand(id, false);
    const open = new Set(tree.expanded()),
      next = new Set<string>();
    for (const id of chain) {
      if (!open.has(id)) {
        tree.expand(id, true);
        next.add(id);
      } else if (autoOpened.has(id)) next.add(id);
    }
    autoOpened = next;
    syncTree(app.getState().selection);
    tree.scrollTo(pick.kind === "node" ? ID.node(pick.tag) : ID.element(pick.tag), align);
  }

  /** Expand the groups that hold a pick, then select and scroll to its row. */
  function reveal(pick, align = "center") {
    if (largeGroup(pick, ctx.g)) {
      tree.expand("g:selection", true);
      tree.scrollTo((pick.kind === "node" ? "N:" : "E:") + pick.tag, "nearest");
      return;
    }
    const chain = ancestorsOf(ctx.g, pick);
    if (!chain) return;
    const open = new Set(tree.expanded());
    for (const id of chain) if (!open.has(id)) tree.expand(id, true);
    syncTree(app.getState().selection);
    tree.scrollTo(pick.kind === "node" ? ID.node(pick.tag) : ID.element(pick.tag), align);
  }

  function syncTree(sel) {
    const ids = [];
    const g = ctx.g;
    ctx.groupSel = new Map();
    if (g) {
      const bump = (id) => ctx.groupSel.set(id, (ctx.groupSel.get(id) ?? 0) + 1);
      const fixed = ctx.fixed,
        mass = ctx.mass?.byNode;
      for (const tag of sel.nodes) {
        ids.push(ID.node(tag), "N:" + tag);
        if (fixed.has(tag)) ids.push(ID.support(tag));
        if (mass?.has(tag)) ids.push(ID.mass(tag));
      }
      for (const tag of sel.elements) ids.push(ID.element(tag), "E:" + tag);
      for (const [kind, tags] of [
        ["node", sel.nodes],
        ["element", sel.elements],
      ]) {
        for (const tag of tags) {
          const chain = ancestorsOf(g, { kind, tag });
          if (chain) for (const id of chain) bump(id);
        }
      }
    }
    if (echo) {
      ids.push(...echo);
      echo = null;
    }
    tree.select(ids);
    tree.refresh();
  }

  // ---- Hover: rows report it to the shared state; hover from elsewhere marks the matching row.
  let hovered = null;
  /** Full text for rows whose label or detail may not fit the dock. */
  function rowTip(n) {
    if (n.orgGroup) return (n.orgGroup.name ?? n.orgGroup.id) + " · " + n.orgGroup.kind;
    if (n.check)
      return n.check.message + (n.items ? ` · ${ui.formatInt(n.items)} item${n.items === 1 ? "" : "s"}` : "");
    if (n.prop?.source) return n.label + " · Double-click or press Enter · " + sourceLabel(n.prop.source);
    if (n.prop) return `${n.label}${n.detail ? " · " + n.detail : ""}`;
    if (n.id?.startsWith("g:") || n.id?.startsWith("k:"))
      return String(n.label).length > 14 || n.detail ? [n.label, n.detail].filter(Boolean).join(" · ") : null;
    return [n.label, n.detail].filter(Boolean).join(" · ") || null;
  }

  // ---- Context menus.
  function contextMenu(n, ev) {
    if (n.orgGroup) {
      ev.preventDefault();
      const items = [
        { id: "visibility", label: n.muted ? "Show group" : "Hide group" },
        { id: "isolation", label: "Toggle isolation" },
      ];
      if (n.orgGroup.kind === "session")
        items.push({ id: "rename", label: "Rename…" }, { id: "remove", label: "Remove group" });
      ui.showContextMenu(ev, items, ({ id }) =>
        id === "rename"
          ? nameGroup(n.orgGroup)
          : id === "remove"
            ? app.removeGroup(n.orgGroup.id)
            : action(id, n),
      );
      return;
    }
    const items = [];
    const picks = picksOfRow(n);
    const isType = n.id.startsWith("g:type:");
    if (n instanceof ElementRow) {
      const hidden = ctx.view.hiddenElements.has(n.e.id);
      items.push(
        { id: "select", label: "Select", icon: "pointer" },
        { id: "fit", label: "Select and fit", icon: "fit" },
        { type: "separator" },
        { id: hidden ? "show" : "hide", label: hidden ? "Show" : "Hide", icon: hidden ? "eye" : "eye-off" },
        { id: "isolate", label: "Isolate", icon: "isolate" },
        { type: "separator" },
        { id: "copy", label: "Copy tag", icon: "copy" },
      );
    } else if (n instanceof NodeRow) {
      items.push(
        { id: "select", label: "Select", icon: "pointer" },
        { id: "fit", label: "Select and fit", icon: "fit" },
        { type: "separator" },
        { id: "hide-connected", label: "Hide connected elements", icon: "eye-off" },
        { id: "isolate-connected", label: "Isolate connected elements", icon: "isolate" },
        { type: "separator" },
        { id: "copy", label: "Copy tag", icon: "copy" },
      );
    } else if (isType) {
      const hidden = !!ctx.view.hiddenTypes[n.type];
      items.push(
        { id: "select-type", label: `Select all ${n.type}`, icon: "pointer" },
        { type: "separator" },
        {
          id: "toggle-type",
          label: hidden ? "Show this type" : "Hide this type",
          icon: hidden ? "eye" : "eye-off",
        },
        { id: "isolate-type", label: "Isolate this type", icon: "isolate" },
      );
    } else if (n.id === "g:elements") {
      items.push({ id: "select-elements", label: "Select all elements", icon: "pointer" });
    } else if (n.id === "g:nodes") {
      items.push({ id: "select-nodes", label: "Select all nodes", icon: "pointer" });
    } else if (n.bucket) {
      items.push({ id: "select-bucket", label: `Select these ${ui.formatInt(n.count)}`, icon: "pointer" });
    } else if (picks.length) {
      items.push(
        { id: "select", label: n.check ? "Select" : "Select nodes", icon: "pointer" },
        { id: "fit", label: "Select and fit", icon: "fit" },
      );
    }
    if (n.prop?.source) items.push({ id: "source", label: sourceLabel(n.prop.source), icon: "file-code" });
    if (n.prop) items.push({ id: "copy-prop", label: "Copy as text", icon: "copy" });
    const vis = ctx.view;
    if (Object.keys(vis.hiddenTypes).length || vis.hiddenElements.size || vis.isolatedElements.size)
      items.push(...(items.length ? [{ type: "separator" }] : []), {
        id: "show-all",
        label: "Show all",
        icon: "eye",
      });
    if (!items.length) return;
    ev.preventDefault();
    ui.showContextMenu(ev, items, (item) => menu(item.id, n, picks));
  }
  function menu(id, n, picks) {
    const g = ctx.g;
    switch (id) {
      case "select":
        selectPicks(picks);
        break;
      case "fit":
        selectPicks(picks);
        fitSelection(app);
        break;
      case "show":
        hideElements([n.e.id], false);
        break;
      case "hide":
        hideElements([n.e.id]);
        break;
      case "isolate":
        isolateElements([n.e.id]);
        break;
      case "hide-connected":
        hideElements(connected([n.tag]));
        break;
      case "isolate-connected":
        isolateElements(connected([n.tag]));
        break;
      case "copy":
        void ui.copyText(String(n.tag ?? n.e?.id));
        break;
      case "select-type":
        selectPicks(elementsOfType(g, n.type).map((tag) => ({ kind: "element", tag })));
        break;
      case "toggle-type":
        app.toggleType(n.type);
        break;
      case "isolate-type":
        isolateType(n.type);
        break;
      case "select-elements":
        selectPicks(g.elements.map((e) => ({ kind: "element", tag: e.id })));
        break;
      case "select-nodes":
        selectPicks(g.nodeIds.map((tag) => ({ kind: "node", tag })));
        break;
      case "select-bucket":
        selectPicks([...n.children].map((r) => pickOf(r.id)));
        break;
      case "source":
        activate(n);
        break;
      case "copy-prop":
        void ui.copyText(propText(n.prop));
        break;
      case "show-all":
        showAll();
        break;
    }
  }

  // ---- Find by tag.
  function findExamples(g) {
    const node = g.nodeIds[0],
      element = g.elements[0]?.id;
    return [node != null && `n ${node}`, element != null && `e ${element}`].filter(Boolean).join(" or ");
  }
  // The query that made the current selection, until the selection or the text moves on.
  let committed = null;
  function previewFind(text) {
    const g = ctx.g;
    findHint.textContent = "";
    findHint.classList.remove("is-error");
    if (!text.trim() || !g) {
      find.update({ count: null });
      return;
    }
    const q = parseFind(text);
    if (!q) {
      find.update({ count: "?" });
      const ex = findExamples(g);
      findHint.textContent = ex ? `Type a tag or range: ${ex}` : "Type a node or element tag";
      return;
    }
    const r = resolveFind(g, q);
    const n = r.picks.length;
    find.update({ count: n ? (n === 1 ? r.kind : `${ui.formatInt(n)} ${r.kind}s`) : "none" });
    if (!n) {
      findHint.textContent = `No ${q.kind ?? "node or element"} ${q.tags.length === 1 ? q.tags[0] : "with these tags"}`;
      findHint.classList.add("is-error");
    } else if (r.ambiguous) {
      const other = r.kind === "node" ? "element" : "node";
      findHint.textContent =
        q.tags.length === 1
          ? `Also ${other === "node" ? "a" : "an"} ${other}: type ${other[0]} ${q.tags[0]}`
          : `Also ${other}s: type ${other[0]} ${text.trim()}`;
    }
  }
  function commitFind(text) {
    const g = ctx.g;
    if (!g) return;
    const q = parseFind(text);
    if (!q) {
      previewFind(text);
      return;
    }
    const r = resolveFind(g, q);
    if (!r.picks.length) {
      previewFind(text);
      return;
    }
    committed = null;
    selectPicks(r.picks);
    committed = { text, selection: app.getState().selection };
    autoReveal(r.picks[0], "center");
    const fitted = fitSelection(app);
    findHint.classList.remove("is-error");
    const what =
      r.picks.length === 1
        ? `${r.kind === "node" ? "Node" : "Element"} ${r.picks[0].tag}`
        : `${ui.formatInt(r.picks.length)} ${r.kind}s`;
    findHint.textContent = `${what} selected${fitted ? " and framed" : ""}${r.missing ? ` · ${ui.formatInt(r.missing)} not found` : ""}`;
  }

  // ---- Details of a section, material or transformation picked in the tree.
  const definitionHeading = ui.h("div", { class: "browser-definition-heading" });
  const definitionBody = ui.h("div", { class: "browser-definition-body" });
  const sectionPreview = ui.h("div", { class: "browser-section-preview", hidden: true });
  const detailClose = ui.createIconButton({
    icon: "x",
    label: "Close",
    size: "sm",
    onClick: () => showDetails(null),
  });
  const empty = ui.h(
    "div",
    { class: "browser-details-empty" },
    "Select a material, section or transformation in the tree.",
  );
  details.append(
    ui.h(
      "div",
      { class: "browser-details-head" },
      ui.h("span", { class: "browser-details-title" }),
      ui.h("span", { class: "browser-preview-label" }, "Definition preview"),
      detailClose.el,
    ),
    empty,
    definitionHeading,
    sectionPreview,
    definitionBody,
  );
  function propRows(p) {
    const rows: { label: string; value: unknown; kind?: string }[] = [
      { label: "Tag", value: String(p.tag) },
      { label: "Type", value: p.type },
    ];
    if (p.kind) rows.push({ label: "Kind", value: p.kind });
    if (p.fiberCount != null) rows.push({ label: "Fibres", value: p.fiberCount, kind: "int" });
    for (const [k, v] of Object.entries(p)) {
      if (["tag", "type", "kind", "fiberCount", "fibers"].includes(k)) continue;
      rows.push({
        label: k,
        value: Array.isArray(v) ? v.join("  ") : v != null && typeof v === "object" ? JSON.stringify(v) : v,
      });
    }
    return rows;
  }
  const propText = (p) =>
    propRows(p)
      .map((r) => `${r.label}\t${r.value}`)
      .join("\n");
  let preview: ReturnType<typeof createFibreView> | null = null;
  // Leave room for the preview title, section type and fibre controls.
  const drawingHeight = () => Math.max(140, Math.min(240, details.clientHeight - 94));
  const resizePreview = new ResizeObserver(() => preview?.update({ maxHeight: drawingHeight() }));
  resizePreview.observe(details);
  cleanups.push(() => resizePreview.disconnect());
  let previewId = 0;
  function clearPreview() {
    previewId++;
    preview?.destroy();
    preview = null;
    sectionPreview.replaceChildren();
    sectionPreview.hidden = true;
  }
  async function showSection(prop) {
    const request = previewId;
    const { geometry } = app.currentModel();
    const tag = String(prop.baseSection ?? prop.tag);
    const profile = cleanProfile(geometry?.profiles?.[tag]);
    if (!profile && !prop.fiberCount && prop.baseSection == null) return;
    const draw = (section) => {
      const { model, view } = app.getState();
      const props = {
        section,
        maxHeight: drawingHeight(),
        profile,
        digits: view.digits,
        lengthUnit: view.units.length,
        materialName: (id) => {
          const m = model.properties.data?.materials?.find((m) => String(m.tag) === String(id));
          return m ? m.type + " · " + id : "Material " + id;
        },
      };
      if (preview) preview.update(props);
      else {
        preview = createFibreView(props);
        sectionPreview.replaceChildren(preview.el);
      }
    };
    sectionPreview.hidden = false;
    if (profile) draw(null);
    else sectionPreview.textContent = "Loading section…";
    const result = await app.loadSection(tag);
    if (request !== previewId || app.currentModel().geometry !== geometry) return;
    if (result?.data?.fibers?.length) draw(result.data);
    else if (!profile) sectionPreview.textContent = "Fibre geometry unavailable.";
  }
  let definition = null;
  function definitionLinks(node, g: Geometry) {
    if (!g || node.group === "transforms") return;
    const material = node.group === "materials";
    const tag = String(node.prop.tag);
    const profiles = new Set(
      Object.entries(g.profiles ?? {})
        .filter(([, p]) => material && p.materials?.some((id) => String(id) === tag))
        .map(([key]) => key),
    );
    const linked = g.elements.filter((e) =>
      material
        ? String(e.material) === tag || profiles.has(String(e.profile))
        : String(e.section) === tag || String(e.profile) === tag,
    );
    if (!linked.length) return;
    const count = ui.formatInt(linked.length);
    const label = "Select " + count + " linked element" + (linked.length === 1 ? "" : "s");
    const button = ui.createButton({
      label: count + " linked",
      icon: "box-select",
      size: "sm",
      variant: "quiet",
      onClick() {
        showDetails(null);
        selectPicks(linked.map(({ id }) => ({ kind: "element", tag: id })));
        fitSelection(app);
      },
    });
    button.el.setAttribute("aria-label", label);
    ui.setTip(button.el, label);
    definitionHeading.append(button.el);
  }
  function showDetails(node) {
    definition = node ? { ...node, units: app.getState().view.units } : null;
    clearPreview();
    definitionHeading.replaceChildren();
    definitionBody.replaceChildren();
    details.querySelector(".browser-definition-raw")?.remove();
    details.scrollTop = 0;
    empty.hidden = !!node;
    detailClose.el.hidden = !node;
    const title = details.querySelector(".browser-details-title");
    title.textContent = "";
    if (!node) return;
    const { view } = app.getState();
    if (node.group === "sections") void showSection(node.prop);
    const what = { sections: "Section", materials: "Material", transforms: "Transformation" }[node.group];
    title.textContent = `${what} ${node.prop.tag}`;
    definitionHeading.append(ui.h("h3", null, node.prop.type));
    definitionBody.append(definitionSummary(node.group, node.prop, view.units, view.digits));
    definitionLinks(node, app.currentModel().geometry);
    const raw = ui.h(
      "details",
      { class: "browser-definition-raw" },
      ui.h("summary", null, "Raw definition"),
      ui.createButton({
        label: "Copy raw definition",
        size: "sm",
        onClick: () => void ui.copyText(JSON.stringify(node.prop, null, 2)),
      }).el,
    );
    raw.addEventListener("toggle", () => {
      if (raw.open && !raw.querySelector("pre"))
        raw.append(ui.h("pre", null, JSON.stringify(node.prop, null, 2)));
    });
    details.append(raw);
  }

  showDetails(null);

  // ---- Vital signs.
  function text(value, unit, copy, tip) {
    const el = ui.h(
      "span",
      {
        class: ui.cx("browser-vital", { "is-copy": copy != null }),
        role: copy != null ? "button" : null,
        tabindex: copy != null ? "0" : null,
      },
      ui.h("span", null, value),
      unit ? ui.h("span", { class: "browser-vital-unit" }, unit) : null,
    );
    if (tip) ui.setTip(el, copy != null ? tip + " · click to copy" : tip);
    if (copy != null) el.addEventListener("click", () => void ui.copyText(copy));
    return el;
  }
  function paintVitals(s, g) {
    modelName.textContent = app.modelTitle() ?? "";
    modelName.hidden = !modelName.textContent;
    const u = s.view.units,
      sum = s.run.geometry === g ? s.run.summary : s.model.summary;
    const b = bounds(g);
    const size = b.max.map((v, k) => v - b.min[k]).slice(0, Math.max(g.ndm, 1));
    const ndf = sum?.ndf ?? null;
    const fixedDofs = g.fixed.reduce((n, f) => n + f.dofs.length, 0);
    const mi = massInfo(g);
    const mass = sum?.totalMass ?? mi?.total ?? null;
    const rows = [
      ...(s.organization.metadata.data?.units
        ? [
            {
              label: "Model units",
              value: Object.values(s.organization.metadata.data.units).filter(Boolean).join(" · "),
            },
          ]
        : []),
      { label: "Nodes", value: g.nodeIds.length, kind: "int" },
      {
        label: "Elements",
        value: g.elements.length,
        kind: "int",
        title: typeCounts(g)
          .map(([t, n]) => `${t}: ${ui.formatInt(n)}`)
          .join("\n"),
      },
      ndf
        ? {
            label: "DOFs",
            value: ndf * g.nodeIds.length,
            kind: "int",
            copy: String(ndf * g.nodeIds.length),
            title: `${ui.formatInt(ndf * g.nodeIds.length - fixedDofs)} free, ${ui.formatInt(fixedDofs)} fixed`,
          }
        : { label: "DOFs", na: true, title: "The engine does not report ndf" },
      {
        label: "Size",
        node: text(size.map((v) => fmt(v)).join(" × "), u.length, size.join("\t"), "Bounding box in x, y, z"),
      },
      ...(mass == null
        ? [{ label: "Mass", na: true }]
        : Array.from(mass)
            .slice(0, g.ndm)
            .map((v, k) => ({
              label: "Mass " + "xyz"[k],
              node: text(fmt(v), u.mass || "model mass", String(v), "Total translational mass"),
            }))),
    ];
    const dims = g.ndm === 3 ? "3D" : g.ndm === 2 ? "2D" : "1D";
    const collapsed = s.layout.browser?.vitals ?? false;
    vitals.update({
      digits: s.view.digits,
      sections: [
        { id: "vitals", title: "Model details", collapsed, meta: ndf ? `${dims} · ndf ${ndf}` : dims, rows },
      ],
    });
  }

  // ---- Panel states.
  function showState(kind, s) {
    const content = kind === "ready";
    workspace.hidden = !content;
    if (!content) {
      visEl.hidden = true;
      showDetails(null);
    }
    ui.clear(stateHost);
    stateHost.hidden = content;
    if (content) return;
    if (kind === "none")
      stateHost.append(
        ui.createEmptyState({
          icon: "tree",
          title: "No script open",
          help: "Open a script to see its nodes, elements, sections and checks.",
          action: s.metaError
            ? undefined
            : { label: "Open script…", icon: "folder-open", onClick: () => app.runCommand("app.open") },
        }).el,
      );
    else if (kind === "loading")
      stateHost.append(
        ui.h(
          "div",
          { class: "browser-loading" },
          ui.createSpinner({ size: 12 }).el,
          ui.h("span", null, "Building the model…"),
        ),
        ui.createSkeleton({ rows: 9 }).el,
      );
    else if (kind === "error")
      stateHost.append(
        ui.createEmptyState({
          icon: "error",
          tone: "failed",
          title: "The model did not build",
          help: s.model.error ?? "The script failed before its first analyze.",
          action: s.commands.has("focus.editor")
            ? { label: "Show the script", icon: "code", onClick: () => app.runCommand("focus.editor") }
            : undefined,
        }).el,
      );
    else
      stateHost.append(
        ui.createEmptyState({
          icon: "pending",
          title: "Waiting for the model",
          help: "The run has not reported its geometry yet.",
        }).el,
      );
  }

  // ---- Model health: engine checks folded into the preflight report, computed after first paint.
  let healthTimer = null;
  function paintHealth(s, g) {
    const info = checkList(s, g);
    const engine =
      info.source === "engine"
        ? info.list
        : info.error
          ? [{ level: "warn" as const, code: "engine-error", message: "Engine checks failed: " + info.error }]
          : null;
    const { key, input } = healthInputs(app, s, g, engine);
    const report = cachedHealth(g, key);
    if (report) {
      health.paint(report, s);
      return;
    }
    health.paint(latestHealth(g), s, true);
    clearTimeout(healthTimer);
    healthTimer = setTimeout(() => {
      if (ctx.g !== g) return;
      computeHealth(g, key, input());
      paintHealth(app.getState(), g);
    }, HEALTH_DEBOUNCE_MS);
  }
  cleanups.push(() => clearTimeout(healthTimer));

  // ---- Subscriptions.
  let lastStruct = null,
    lastProps = null,
    lastChecksKey = null,
    lastPath;
  const largeGroup = (pick, geom) =>
    pick && (pick.kind === "node" ? geom.nodeIds.length : geom.elements.length) > 200;
  function selectionGroup(sel, g) {
    const p = sel.primary;
    if (!largeGroup(p, g)) return [];
    const n = sel.nodes.size + sel.elements.size;
    const row = (kind, tag) => ({
      id: (kind === "node" ? "N:" : "E:") + tag,
      label: kind + " " + tag,
      icon: kind,
      detail: kind === p.kind && tag === p.tag && n > 1 ? "primary" : "",
    });
    const children: { id: string; label: string; icon?: string; detail?: string }[] = [row(p.kind, p.tag)];
    for (const [kind, tags] of [
      ["node", sel.nodes],
      ["element", sel.elements],
    ]) {
      for (const tag of tags) {
        if (children.length >= 200) break;
        if (kind !== p.kind || tag !== p.tag) children.push(row(kind, tag));
      }
    }
    if (n > children.length)
      children.push({ id: "selection:more", label: ui.formatInt(n - children.length) + " more selected" });
    return [{ id: "g:selection", label: "Selection", count: n, children }];
  }
  function rebuild(s, g) {
    const st = structureOf(g);
    const info = checkList(s, g);
    paintHealth(s, g);
    const groups = app.groups(),
      levels = app.levels();
    const colors = ["#438ad5", "#d67548", "#59a58f", "#ab76cb", "#c5a440", "#ba6180"];
    const byId = new Map<
      string,
      { id: string; orgGroup: Group; label: HTMLElement; count: number; muted: boolean; children: unknown[] }
    >(
      groups.map((group, i) => {
        const swatch = ui.h("span", { class: "browser-swatch" });
        swatch.style.background =
          s.organization.colors.get(JSON.stringify([s.run.path ?? s.script?.path, group.id])) ??
          colors[i % colors.length];
        return [
          group.id,
          {
            id: "group:" + group.id,
            orgGroup: group,
            label: ui.h("span", null, swatch, group.name ?? group.id),
            count: app.groupMembership(group).elements.length,
            muted: s.organization.hidden.has(group.id),
            children: [],
          },
        ];
      }),
    );
    const top = [];
    for (const row of byId.values()) (byId.get(row.orgGroup.parent)?.children ?? top).push(row);
    const organization = [
      { id: "g:groups", label: "Groups", count: groups.length, children: top },
      {
        id: "g:levels",
        label: "Levels",
        count: levels.length,
        children: levels.map((level) => ({
          id: "level:" + level.id,
          level,
          label: level.name ?? level.id,
          detail: [fmt(level.z), s.view.units.length].filter(Boolean).join(" "),
        })),
      },
    ];
    roots = [
      ...organization,
      st.nodes,
      st.elements,
      ...propertyGroups(s.model.properties),
      st.supports,
      st.constraints,
      st.masses,
      ...selectionGroup(s.selection, g),
    ];
    lastStruct = st;
    lastProps = s.model.properties;
    lastChecksKey = info.list;
    tree.update({ roots });
  }
  cleanups.push(
    app.select(
      (s) => {
        const g = displayGeometry(s);
        return g ? g : s.model.status + (s.script ? "" : ":none") + (s.metaError ?? "");
      },
      (_, s) => {
        const g = displayGeometry(s);
        if (!g) {
          // Rows read the geometry through getters: drop them with it.
          if (ctx.g) {
            roots = [];
            tree.update({ roots });
          }
          ctx.g = null;
          showState(
            !s.script
              ? "none"
              : s.model.status === "loading"
                ? "loading"
                : s.model.status === "error"
                  ? "error"
                  : "waiting",
            s,
          );
          return;
        }
        if (ctx.g !== g) {
          autoOpened = new Set();
          const examples = findExamples(g);
          find.update({
            placeholder: examples ? `Find by tag, e.g. ${examples}` : "Find node or element by tag",
          });
        }
        // Another script starts from the default tree and an empty find field.
        if ((s.script?.path ?? null) !== lastPath) {
          if (lastPath !== undefined) {
            tree.update({ expanded: DEFAULT_EXPANDED });
            find.update({ value: "", count: null });
            findHint.textContent = "";
            committed = null;
            showDetails(null);
          }
          lastPath = s.script?.path ?? null;
        }
        ctx.g = g;
        ctx.ndm = g.ndm;
        ctx.fixed = fixedByNode(g);
        ctx.mass = massInfo(g);
        ctx.summary = s.run.geometry === g ? s.run.summary : s.model.summary;
        showState("ready", s);
        // Basic checks are linear in the model: compute them after the first paint.
        if (basicFor !== g) {
          basic = null;
          const target = g;
          setTimeout(() => {
            if (ctx.g !== target) return;
            basic = basicMemo.get(target) ?? basicChecks(target);
            basicMemo.set(target, basic);
            basicFor = target;
            const st = app.getState();
            if (checkList(st, target).source === "basic") rebuild(st, target);
          }, BASIC_CHECKS_DEFER_MS);
        }
        rebuild(s, g);
        paintVitals(s, g);
        previewFind(find.value());
        syncTree(s.selection);
      },
    ),
  );
  // A load issued just before a run starts is discarded by the state but stays "loading", so ask
  // again whenever the run or its geometry changes. Cached and in-flight loads return at once.
  cleanups.push(
    watch(
      app,
      (s) => [displayGeometry(s), s.run.id, s.run.geometry, s.run.firstFrame, s.model.modelId],
      () => {
        if (!ctx.g) return;
        void app.loadModelMetadata();
        void app.loadProperties();
        void app.loadChecks();
      },
    ),
  );
  cleanups.push(
    watch(
      app,
      (s) => [s.organization.metadata, s.organization.hidden, s.organization.session, s.organization.colors],
      (s) => {
        if (ctx.g) {
          rebuild(s, ctx.g);
          paintVitals(s, ctx.g);
        }
      },
    ),
  );
  cleanups.push(
    watch(
      app,
      (s) => [s.run.reactions, s.view.units, s.run.count > s.run.firstFrame],
      (s) => {
        if (ctx.g) paintHealth(s, ctx.g);
      },
    ),
  );
  cleanups.push(
    app.select(
      (s) => s.model.properties,
      (_, s) => {
        if (ctx.g && lastStruct && lastProps !== s.model.properties) rebuild(s, ctx.g);
      },
    ),
  );
  cleanups.push(
    app.select(
      (s) => s.model.checks,
      (_, s) => {
        if (ctx.g && lastStruct && checkList(s, ctx.g).list !== lastChecksKey) rebuild(s, ctx.g);
      },
    ),
  );
  cleanups.push(
    watch(
      app,
      (s) => [s.view.units, s.view.digits, s.model.summary, s.run.summary, s.layout.browser],
      (s) => {
        if (definition && (ctx.digits !== s.view.digits || definition.units !== s.view.units)) {
          definition.units = s.view.units;
          definitionBody.firstElementChild?.replaceWith(
            definitionSummary(definition.group, definition.prop, s.view.units, s.view.digits),
          );
        }
        ctx.digits = s.view.digits;
        ctx.summary = s.run.geometry && s.run.geometry === ctx.g ? s.run.summary : s.model.summary;
        if (ctx.g) {
          paintVitals(s, ctx.g);
          tree.refresh();
        }
      },
    ),
  );
  // Selection: select and highlight, scroll only when the row is already visible.
  let lastSel = null;
  cleanups.push(
    app.select(
      (s) => s.selection,
      (sel) => {
        if (sel.nodes === lastSel?.nodes && sel.elements === lastSel?.elements) {
          lastSel = sel;
          return;
        }
        lastSel = sel;
        ctx.sel = sel;
        if (definition) showDetails(null);
        if (!ctx.g) return;
        const p = sel.primary;
        if (!internal) navRun = false;
        // A query whose selection has gone is stale; text the user is still editing stays.
        if (committed && committed.selection !== sel) {
          if (find.value() === committed.text) {
            find.input.value = ""; // the field keeps a focused input's text through update()
            find.update({ value: "", count: null });
          }
          committed = null;
          previewFind(find.value());
        } else if (!committed) previewFind(find.value());
        roots = [...roots.filter((r) => r.id !== "g:selection"), ...selectionGroup(sel, ctx.g)];
        tree.update({ roots });
        syncTree(sel);
        // A single item picked elsewhere is revealed: at most one bucket of rows opens for it.
        if (internal) return;
        if (p && sel.nodes.size + sel.elements.size === 1) {
          autoReveal(p);
          return;
        }
        if (largeGroup(p, ctx.g)) tree.scrollTo("g:selection", "start");
        else if (p) tree.scrollTo(p.kind === "node" ? ID.node(p.tag) : ID.element(p.tag), "nearest");
      },
    ),
  );
  // Visibility.
  let lastVis = null;
  cleanups.push(
    app.select(
      (s) => s.view,
      (view) => {
        ctx.view = view;
        const key = [view.hiddenTypes, view.hiddenElements, view.isolatedElements];
        if (lastVis && key.every((v, i) => v === lastVis[i])) return;
        lastVis = key;
        const types = Object.keys(view.hiddenTypes).filter((t) => view.hiddenTypes[t]);
        const parts = [];
        const plural = (n, word) => `${ui.formatInt(n)} ${word}${n === 1 ? "" : "s"}`;
        if (view.isolatedElements.size) parts.push(`${ui.formatInt(view.isolatedElements.size)} isolated`);
        if (types.length) parts.push(`${plural(types.length, "type")} off`);
        if (view.hiddenElements.size) parts.push(`${ui.formatInt(view.hiddenElements.size)} hidden`);
        visText.textContent = parts.join(" · ");
        ui.setTip(
          visText,
          [
            view.isolatedElements.size
              ? `${ui.formatInt(view.isolatedElements.size)} elements isolated`
              : null,
            ...types.map((t) => `${t} hidden`),
            view.hiddenElements.size
              ? `${ui.formatInt(view.hiddenElements.size)} elements hidden one by one`
              : null,
          ]
            .filter(Boolean)
            .join("\n"),
        );
        visEl.hidden = !parts.length || !ctx.g;
        tree.refresh();
      },
    ),
  );

  cleanups.push(
    app.select(
      (s) => s.selection.hover,
      (pick) => {
        tree.update({
          hovered: pick ? (pick.kind === "node" ? ID.node(pick.tag) : ID.element(pick.tag)) : null,
        });
      },
    ),
  );

  // ---- Commands tied to this panel.
  let checkCursor = -1;
  const reg = (c) => cleanups.push(app.registerCommand(c));
  function chooseScope(group) {
    const entries: ScopeEntry[] = group ? app.groups() : app.levels();
    const byId = new Map(entries.map((e) => [e.id, e] as const));
    const chooser = ui.createCommandPalette({
      placeholder: group ? "Find a group…" : "Find a level…",
      commands: entries.map((e) => ({
        id: e.id,
        title: e.name ?? e.id,
        group: group ? (byId.get(e.parent)?.name ?? e.kind) : "Levels",
        detail: group
          ? ui.formatInt(app.groupMembership(e).elements.length) + " elements"
          : [fmt(e.z), ctx.view.units.length].filter(Boolean).join(" "),
      })),
      onRun: ({ id }) => {
        app.runCommand("focus.browser");
        openPage("tree");
        tree.expand(group ? "g:groups" : "g:levels", true);
        const item = byId.get(id),
          rowId = (group ? "group:" : "level:") + id;
        const parents = [];
        for (let e = byId.get(item.parent); e; e = byId.get(e.parent)) parents.push(e.id);
        for (const parent of parents.reverse()) tree.expand("group:" + parent, true);
        onTreeSelect([rowId], { id: rowId, [group ? "orgGroup" : "level"]: item });
        tree.focus();
      },
      onClose: () => chooser.destroy(),
    });
    chooser.open();
  }
  reg({
    id: "browser.select-group",
    title: "Select a model group…",
    group: "Model",
    enabled: () => app.groups().length > 0,
    run: () => chooseScope(true),
  });
  reg({
    id: "browser.select-level",
    title: "Select a level…",
    group: "Model",
    enabled: () => app.levels().length > 0,
    run: () => chooseScope(false),
  });
  const focusedGroup = (s) =>
    groupSelection === s.selection.elements && app.groups().find((g) => g.id === groupCursor);
  const groupCommands: [string, string, (group: Group) => unknown, boolean?][] = [
    [
      "visibility",
      "Show or hide selected group",
      (g) => app.setGroupVisible(g.id, app.getState().organization.hidden.has(g.id)),
    ],
    [
      "isolation",
      "Toggle selected group isolation",
      (g) => app.isolateGroup(app.getState().organization.isolated === g.id ? null : g.id),
    ],
    ["rename", "Rename selected group…", nameGroup, true],
    ["remove", "Remove selected group", (g) => app.removeGroup(g.id), true],
  ];
  for (const [id, title, run, session] of groupCommands)
    reg({
      id: "browser.group-" + id,
      title,
      group: "Model",
      enabled: (s) => {
        const g = focusedGroup(s);
        return !!g && (!session || g.kind === "session");
      },
      run: () => run(focusedGroup(app.getState())),
    });
  reg({
    id: "browser.create-group",
    title: "Group current selection…",
    group: "Model",
    enabled: (s) => !!s.selection.primary,
    run: () => nameGroup(),
  });
  reg({ id: "browser.color-groups", title: "Colour by group", group: "Model", run: () => action("colour") });
  reg({
    id: "browser.find",
    title: "Find node or element by tag",
    group: "Model",
    shortcut: "Mod+F",
    icon: "search",
    run: () => {
      if (app.getState().commands.has("focus.browser")) void app.runCommand("focus.browser");
      requestAnimationFrame(() => {
        openPage("tree");
        find.focus();
        find.input.select();
      });
    },
  });
  reg({
    id: "browser.reveal",
    title: "Reveal selection in the model tree",
    group: "Model",
    icon: "tree",
    enabled: (s) => !!s.selection.primary,
    run: () => {
      if (app.getState().commands.has("focus.browser")) void app.runCommand("focus.browser");
      const p = app.getState().selection.primary;
      if (p && ctx.g)
        requestAnimationFrame(() => {
          openPage("tree");
          reveal(p);
          tree.focus();
        });
    },
  });
  reg({
    id: "browser.next-check",
    title: "Go to next model check",
    group: "Model",
    icon: "warning",
    enabled: () => !!ctx.g,
    run: () => {
      void app.runCommand("focus.browser");
      const list = health.locatable();
      if (!list.length) {
        ui.showToast({ tone: "completed", title: "No model health findings to visit" });
        return;
      }
      checkCursor = (checkCursor + 1) % list.length;
      const item = list[checkCursor];
      openPage("health");
      const row = health.rowFor(item.id);
      row?.scrollIntoView({ block: "nearest" });
      jump(item);
      row?.focus();
    },
  });

  return () => {
    d.run();
    for (const fn of cleanups.reverse()) fn();
    vitals.destroy();
    clearPreview();
    root.replaceChildren();
  };
}

/** Model-check count on the Model tab: the engine's checks, or the basic ones from the geometry. */
const basicMemo = new WeakMap();
function badge(s) {
  const g = displayGeometry(s);
  if (!g) return null;
  const res = s.model.checks;
  let list = res.status === "ready" && Array.isArray(res.data) ? res.data : null;
  if (!list && (res.status === "error" || res.unsupported)) {
    if (!basicMemo.has(g)) basicMemo.set(g, basicChecks(g));
    list = basicMemo.get(g);
  }
  const report = latestHealth(g);
  if (report)
    return report.counts.error + report.counts.warn
      ? {
          text: String(report.counts.error + report.counts.warn),
          tone: report.counts.error ? "error" : "warn",
        }
      : null;
  if (!list) return null;
  const errors = list.filter((c) => c.level === "error").length,
    warns = list.filter((c) => c.level === "warn").length;
  return errors + warns ? { text: String(errors + warns), tone: errors ? "error" : "warn" } : null;
}

export default { id: "browser", panels: [{ title: "Model", slot: "left", mount, badge }] } satisfies Feature;
