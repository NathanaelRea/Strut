// The app reads synchronously. Hydrate once, then coalesce writes while a request is in flight.
// Mock pages and the short retry list remain browser-local.
const failuresKey = "strut.gui.open-failures.v1";
const migrated = "strut.gui.imported.v1";
const legacyKeys = ["strut.gui.preferences.v1", "strut.gui.displayPresets.v1"];

function read(key: string) {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function write(key: string, value: string) {
  try {
    localStorage.setItem(key, value);
  } catch {
    // Browser storage is optional.
  }
}

async function save(values: Record<string, string>, failures?: unknown[]) {
  const body = JSON.stringify({ values, failures });
  const res = await fetch("/api/settings", {
    method: "PUT",
    headers: { "content-type": "application/json" },
    body,
    keepalive: new Blob([body]).size < 60000,
  });
  if (!res.ok) throw new Error("Settings save failed: " + res.status);
}

export async function createSettings(mock: boolean) {
  const local = {
    getItem: (key: string) => read(mock ? "mock." + key : key),
    setItem: (key: string, value: string) => write(mock ? "mock." + key : key, value),
  };
  if (mock) return local;
  let values: Record<string, string>;
  try {
    const response = await fetch("/api/settings", { signal: AbortSignal.timeout(5000) });
    if (!response.ok) return local;
    values = await response.json();
  } catch {
    return local;
  }
  if (!read(migrated)) {
    const missing: Record<string, string> = {};
    for (const key of legacyKeys) {
      const value = read(key);
      if (value && !(key in values)) {
        try {
          if (typeof JSON.parse(value) === "object") missing[key] = value;
        } catch {
          /* ignore malformed browser preferences */
        }
      }
    }
    let failures: unknown[] = [];
    try {
      const entries = JSON.parse(read(failuresKey) ?? "[]");
      if (Array.isArray(entries))
        failures = entries
          .filter(
            (e) =>
              typeof e?.path === "string" && typeof e.message === "string" && Number.isSafeInteger(e.lastAt),
          )
          .slice(0, 20);
    } catch {
      /* optional legacy list */
    }
    Object.assign(values, missing);
    try {
      if (Object.keys(missing).length || failures.length) await save(missing, failures);
      write(migrated, "1");
    } catch (error) {
      console.warn("Could not import browser settings", error);
    }
  }
  let pending: Record<string, string> = {};
  let saving = false;
  async function flush() {
    if (saving) return;
    saving = true;
    try {
      while (Object.keys(pending).length) {
        const batch = pending;
        pending = {};
        try {
          await save(batch);
        } catch (error) {
          pending = { ...batch, ...pending };
          console.warn("Could not save settings. Will retry on the next change.", error);
          break;
        }
      }
    } finally {
      saving = false;
    }
  }
  return {
    getItem: (key: string) => (key === failuresKey ? read(key) : (values[key] ?? null)),
    setItem(key: string, value: string) {
      if (key === failuresKey) return write(key, value);
      if (values[key] !== value) {
        values[key] = value;
        pending[key] = value;
      }
      void flush();
    },
  };
}
