export const storedValue = (value) => (Number.isFinite(value) ? Number(value.toPrecision(7)) : "");
export const datumSuffix = (datum) => (datum ? "-" + datum.mode + "-" + datum.point.join("_") : "");
export const coverageLabel = (coverage) =>
  coverage ? "from " + coverage.frames + " of " + coverage.total + " frames" : "";
export const frameValues = (columns) =>
  Object.values(columns).map((value) => (value && typeof value === "object" ? JSON.stringify(value) : value));
