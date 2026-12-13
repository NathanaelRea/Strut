// Section cuts sum the recorded global nodal forces and their moments about the chosen datum.
export const storedPrecision =
  "Float32 operands, up to 7 significant digits. Cancellation can reduce moment accuracy.";
export const storedValue = (value) => (Number.isFinite(value) ? Number(value.toPrecision(7)) : "");
export const datumSuffix = (datum) => (datum ? "-" + datum.mode + "-" + datum.point.join("_") : "");
export const coverageLabel = (coverage) =>
  coverage ? "from " + coverage.frames + " of " + coverage.total + " frames" : "";
export const frameValues = (columns) =>
  Object.values(columns).map((value) => (value && typeof value === "object" ? JSON.stringify(value) : value));
