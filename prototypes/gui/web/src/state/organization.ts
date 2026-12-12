import type { Api, Group, ModelMetadata, TagRange, Script } from "../contract.js";

import type { Resource, ResourceFactory } from "./app.js";

const EMPTY = [];
/** Enabled parity case behind a catalog script, when the backend reports one. */
export const parityCase = (row: Pick<Script, "parityCase"> | undefined) => row?.parityCase;
export const parityNote = (row: Pick<Script, "parityCase"> | undefined) =>
  row?.parityCase && `Enabled parity case ${row.parityCase}. GUI runs and recordings may differ.`;
export const PARITY_HELP =
  "Only scripts backed by an enabled OpenSees parity case. GUI runs and recordings may differ from the reference run.";
const COLORS = ["#438ad5", "#d67548", "#59a58f", "#ab76cb", "#c5a440", "#ba6180"];
const members = new WeakMap();
const expand = (ranges: TagRange[] = []) => {
  const tags = [];
  for (const [first, last] of ranges) for (let tag = first; tag <= last; tag++) tags.push(tag);
  return Int32Array.from(tags);
};

/** Metadata resources plus per-model session groups, colors and group visibility. */
export const organizationResources = (resource: ResourceFactory) => ({
  metadata: resource<ModelMetadata>(),
  session: new Map<string, Group[]>(),
  colors: new Map<string, string>(),
  hidden: new Set<string>(),
  hiddenBeforeGroups: new Set<number>(),
  isolated: null as string | null,
  scriptTrees: new Map<string, Resource<Awaited<ReturnType<Api["scriptTree"]>>>>(),
  entriesOnly: true,
  parityOnly: false,
  inspectionFailures: new Map<string, string>(),
});

/** Model grouping, membership, legend and script navigation actions. */
export function createOrganizationState(
  api: Api,
  { app, get, patch, read, geometry, unitsChosen, setUnits },
) {
  let serial = 0,
    groupsCache,
    legendCache,
    catalogCache;
  const modelKey = () => get().run.path ?? get().script?.path;
  // Persist user selections against the inspected snapshot. A changed mesh
  // can reuse node numbers for entirely different parts of the model.
  const groupKey = () => JSON.stringify([modelKey(), app.currentModel().modelId]);
  const groupStorage = (key: string) => "strut.gui.groups.v1." + key;
  const restored = new Map<string, Group[]>();
  function savedGroups(): Group[] {
    const key = groupKey();
    const cached = get().organization.session.get(key) ?? restored.get(key);
    if (cached) return cached;
    const groups: Group[] = [];
    if (app.currentModel().modelId) {
      try {
        const rows = JSON.parse(app.getSetting(groupStorage(key)) ?? "[]");
        for (const row of rows) {
          const validTags = (pairs: unknown) =>
            Array.isArray(pairs) &&
            pairs.every(
              (pair) => Array.isArray(pair) && Number.isSafeInteger(pair[0]) && pair[0] === pair[1],
            );
          if (
            row?.kind === "session" &&
            typeof row.name === "string" &&
            /^session-\d+$/.test(row.id) &&
            validTags(row.nodes) &&
            validTags(row.elements)
          ) {
            groups.push(row);
            serial = Math.max(serial, Number(row.id.slice(8)));
          }
        }
      } catch {
        /* keep the model usable if a saved group was malformed */
      }
    }
    restored.set(key, groups);
    return groups;
  }
  function updateGroups(rows: Group[]) {
    const key = groupKey();
    if (app.currentModel().modelId) app.setSetting(groupStorage(key), JSON.stringify(rows));
    patch("organization", { session: new Map(get().organization.session).set(key, rows) });
  }
  const membership = (item) => {
    if (!item) return null;
    if (!members.has(item)) {
      const elements = expand(item.elements),
        nodes = expand(item.nodes);
      members.set(item, { elements, nodes, elementSet: new Set(elements), nodeSet: new Set(nodes) });
    }
    return members.get(item);
  };
  const actions = {
    /** Load sidecar/derived metadata for the inspected model or active run domain. */
    async loadModelMetadata(force?: boolean) {
      const s = get(),
        id = s.run.geometry ? s.run.id : s.model.modelId;
      if (!id) return;
      const result = await read(
        "organization",
        "metadata",
        null,
        () => (s.run.geometry ? api.runMetadata(id) : api.modelMetadata(id)),
        force,
        () =>
          get().run.geometry ? JSON.stringify([get().run.id, get().run.firstFrame]) : get().model.modelId,
      );
      if (get().organization.metadata === result && result?.status === "ready" && !unitsChosen())
        setUnits(result.data?.units);
      return result;
    },
    /** Return the sidecar/region group tree plus session groups, in display order. */
    groups() {
      const s = get(),
        base = s.organization.metadata.data?.groups ?? EMPTY;
      const extra = savedGroups();
      if (groupsCache?.base !== base || groupsCache?.extra !== extra)
        groupsCache = { base, extra, rows: [...base, ...extra] };
      return groupsCache.rows;
    },
    /** Return the model title, if supplied by a sidecar. */
    modelTitle: () => get().organization.metadata.data?.title ?? null,
    /** Return declared levels with elevations and inclusive node ranges. */
    levels: () => get().organization.metadata.data?.levels ?? EMPTY,
    /** Expand a group or level once to typed tags and constant-time membership sets. */
    groupMembership(item) {
      return membership(
        typeof item === "string" ? actions.groups().find((group) => group.id === item) : item,
      );
    },
    /** Create a named session group from selected elements and their connected nodes. */
    createGroup(name?: string) {
      const { selection } = get();
      if (!selection.elements.size && !selection.nodes.size) return null;
      const nodes = new Set<number>(selection.nodes);
      for (const element of geometry()?.elements ?? EMPTY)
        if (selection.elements.has(element.id)) for (const tag of element.nodes) nodes.add(tag);
      const ranges = (tags: Iterable<number>): TagRange[] => Array.from(tags, (tag) => [tag, tag]);
      const existing = savedGroups();
      const group: Group = {
        id: `session-${++serial}`,
        name: name?.trim() || `Group ${serial}`,
        kind: "session",
        parent: null,
        elements: ranges(selection.elements),
        nodes: ranges(nodes),
      };
      updateGroups([...existing, group]);
      return group;
    },
    /** Rename a session group. */
    renameGroup(id, name) {
      if (name?.trim())
        updateGroups(
          savedGroups().map((group) => (group.id === id ? { ...group, name: name.trim() } : group)),
        );
    },
    /** Remove a session group and restore its visibility. */
    removeGroup(id) {
      if (!savedGroups().some((group) => group.id === id)) return;
      actions.setGroupVisible(id, true);
      if (get().organization.isolated === id) actions.isolateGroup(null);
      updateGroups(savedGroups().filter((group) => group.id !== id));
    },
    /** Select the elements belonging to a group. */
    selectGroup(id: string, mode?: string) {
      const group = actions.groupMembership(id);
      if (group)
        app.setSelection(
          Array.from(group.elements, (tag) => ({ kind: "element", tag })),
          mode,
        );
    },
    /** Hide/show a group. Tags in overlapping hidden groups stay hidden. */
    setGroupVisible(id, visible) {
      const group = actions.groupMembership(id);
      if (!group) return;
      const { organization, view } = get();
      const hidden = new Set(organization.hidden);
      if (visible) hidden.delete(id);
      else hidden.add(id);
      const formerlyClaimed = new Set(),
        claimed = new Set();
      for (const other of organization.hidden)
        for (const tag of actions.groupMembership(other)?.elements ?? EMPTY) formerlyClaimed.add(tag);
      for (const other of hidden)
        for (const tag of actions.groupMembership(other)?.elements ?? EMPTY) claimed.add(tag);
      const hiddenBeforeGroups = new Set(organization.hiddenBeforeGroups),
        tags = new Set(view.hiddenElements);
      for (const tag of claimed) if (!formerlyClaimed.has(tag) && tags.has(tag)) hiddenBeforeGroups.add(tag);
      for (const tag of formerlyClaimed)
        if (!claimed.has(tag) && !hiddenBeforeGroups.delete(tag)) tags.delete(tag);
      for (const tag of claimed) tags.add(tag);
      patch("organization", { hidden, hiddenBeforeGroups });
      app.setView({ hiddenElements: tags });
    },
    /** Isolate a group's elements. Null clears isolation. */
    isolateGroup(id) {
      const group = actions.groupMembership(id);
      if (id != null && !group) return;
      patch("organization", { isolated: id });
      app.setView({ isolatedElements: new Set(group?.elements) });
    },
    /** Override the display color for a group in the current model. */
    setGroupColor(id, color) {
      const colors = new Map(get().organization.colors);
      const key = JSON.stringify([modelKey(), id]);
      if (color) colors.set(key, color);
      else colors.delete(key);
      patch("organization", { colors });
    },
    /** Stable legend and element-color lookup for the current color mode. */
    colorLegend() {
      const s = get(),
        mode = s.view.colorMode,
        model = geometry(),
        groups = actions.groups();
      const keys = [
        mode,
        model,
        groups,
        s.organization.colors,
        s.view.colorBy,
        s.view.elementScalar,
        mode === "section" || mode === "material" ? s.model.elements : null,
      ];
      if (legendCache?.keys.every((value, i) => value === keys[i])) return legendCache.value;
      const entries = [],
        byElement = new Map(),
        categories = new Map();
      function category(id, label, color?: string) {
        if (!categories.has(id)) {
          const entry = { id, label, color: color ?? COLORS[entries.length % COLORS.length] };
          entries.push(entry);
          categories.set(id, entry);
        }
        return categories.get(id);
      }
      if (mode === "group") {
        for (const group of groups) {
          const row = category(
            group.id,
            group.name ?? group.id,
            s.organization.colors.get(JSON.stringify([modelKey(), group.id])),
          );
          for (const tag of membership(group).elements) byElement.set(tag, row.color);
        }
      } else if (mode !== "result") {
        for (const element of model?.elements ?? EMPTY) {
          const props = s.model.elements.get(element.id)?.data?.props;
          const raw =
            mode === "type"
              ? element.type
              : (element[mode] ??
                element.props?.[mode] ??
                props?.[mode] ??
                props?.[`${mode}Tag`] ??
                props?.[mode === "section" ? "sections" : "materials"]);
          const label = raw == null ? "Unassigned" : String(raw);
          byElement.set(element.id, category(label, label).color);
        }
      }
      const value = { mode, entries, byElement, quantity: s.view.elementScalar?.field ?? s.view.colorBy };
      legendCache = { keys, value };
      return value;
    },
    /** Toggle the catalog between all scripts and entries only. */
    setEntriesOnly(entriesOnly) {
      patch("organization", { entriesOnly });
    },
    /** Toggle the catalog between every script and those backed by an enabled parity case. */
    setParityOnly(parityOnly: boolean) {
      patch("organization", { parityOnly });
    },
    /** True when the catalog reports at least one parity-backed script. */
    hasParityScripts() {
      return (get().scripts.data ?? EMPTY).some((row) => parityCase(row));
    },
    /** Hide failed inspections from the default catalog for this session, until a successful retry. */
    noteInspection(path: string, error?: string) {
      const failures = get().organization.inspectionFailures;
      if (failures.get(path) === error) return;
      const next = new Map<string, string>(failures);
      if (error) next.set(path, error);
      else next.delete(path);
      patch("organization", { inspectionFailures: next });
    },
    visibleRecents(): string[] {
      const s = get(),
        parity = s.organization.parityOnly && actions.hasParityScripts();
      if (!s.organization.entriesOnly && !parity) return s.recents;
      const hidden = new Set<string>(
        s.organization.entriesOnly ? s.organization.inspectionFailures.keys() : [],
      );
      const known = new Set<string>();
      for (const row of s.scripts.data ?? []) {
        if (s.organization.entriesOnly && row.role && row.role !== "entry") hidden.add(row.path);
        if (parity && parityCase(row)) known.add(row.path);
      }
      return s.recents.filter((path) => !hidden.has(path) && (!parity || known.has(path)));
    },
    /** Return stable catalog rows for the active filter. Untagged v1 rows count as entries. */
    visibleScripts() {
      const s = get(),
        rows = s.scripts.data ?? EMPTY,
        filter = s.organization.entriesOnly,
        // The filter only applies while the backend reports parity cases, so it never empties
        // the catalog on a backend that does not know about them.
        parity = s.organization.parityOnly && rows.some((row) => parityCase(row)),
        failures = s.organization.inspectionFailures;
      if (
        catalogCache?.rows !== rows ||
        catalogCache.filter !== filter ||
        catalogCache.parity !== parity ||
        catalogCache.failures !== failures
      )
        catalogCache = {
          rows,
          filter,
          parity,
          failures,
          value: rows.filter(
            (row) =>
              (!filter || ((!row.role || row.role === "entry") && !failures.has(row.path))) &&
              (!parity || parityCase(row)),
          ),
        };
      return catalogCache.value;
    },
    /** Return the entry roots of the open script. */
    scriptRoots() {
      const { script, scripts } = get();
      return scripts.data?.find((row) => row.path === script?.path)?.roots ?? script?.roots ?? EMPTY;
    },
    /** Load the editor's include-tree resource for an entry or a chosen root. */
    loadScriptTree(path = get().script?.path, force?: boolean) {
      if (path)
        return read(
          "organization",
          "scriptTrees",
          path,
          () => api.scriptTree(path),
          force,
          () => path,
        );
    },
  };
  return actions;
}
