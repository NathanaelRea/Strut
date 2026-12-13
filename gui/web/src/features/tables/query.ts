// Table filter language. Terms are ANDed; bare tags and tag ranges are ORed among themselves.
//   1656            tag 1656            100-200, 100..200   tag range
//   |u| > 0.01      a numeric condition on any numeric column (ux, |ux|, x, length, ...)
//   fixed, free     nodes with or without supports
//   beam, Shell     elements whose type contains the word (case-insensitive)
//   node=1656       elements connected to node 1656 (node!=1656 excludes them)
// Operators: > >= < <= = == !=. Fields wrapped in |...| compare absolute values.

type Predicate = (row: number) => boolean;
interface QueryContext {
  fields: Record<string, (row: number) => unknown>;
  words(word: string): Predicate | null;
  nodeOf?: ((tag: number) => Predicate) | null;
}

const COND = /(\|?)([a-z][a-z0-9_:]*)(\|?)\s*(>=|<=|!=|==|=|>|<)\s*(-?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?)/gi;
const OPS: Record<string, (left: number, right: number) => boolean> = {
  ">": (a, b) => a > b,
  ">=": (a, b) => a >= b,
  "<": (a, b) => a < b,
  "<=": (a, b) => a <= b,
  "=": (a, b) => a === b,
  "==": (a, b) => a === b,
  "!=": (a, b) => a !== b,
};
const ALIASES: Record<string, string> = {
  u: "mag",
  mag: "mag",
  magnitude: "mag",
  tag: "tag",
  id: "tag",
  len: "length",
  l: "length",
};

/**
 * compile(text, { fields: { name: (i) => number|null }, words(word) -> (i) => bool | null,
 *                 nodeOf?(value) -> (i) => bool })
 *   -> { test(i) | null, fields: Set<string>, error: string | null }
 * fields maps lower-case field names to accessors; `mag` is the result magnitude.
 */
export function compile(text: string, { fields, words, nodeOf }: QueryContext) {
  const used = new Set<string>();
  const tests: Predicate[] = [];
  const tags: [number, number][] = [];
  let error: string | null = null;
  let rest = text.replace(COND, (_, a, name, b, op, num) => {
    let key = name.toLowerCase();
    key = ALIASES[key] ?? key;
    const abs = a === "|" && b === "|";
    const value = Number(num);
    if (key === "node" && nodeOf) {
      if (op !== "=" && op !== "==" && op !== "!=") {
        error = 'Node connectivity supports only "=", "==", and "!="';
        return " ";
      }
      const connected = nodeOf(value);
      tests.push(op === "!=" ? (i) => !connected(i) : connected);
      return " ";
    }
    const get = fields[key];
    if (!get) {
      error = `Unknown column "${name}"`;
      return " ";
    }
    used.add(key);
    const cmp = OPS[op];
    tests.push((i) => {
      let v = get(i);
      if (typeof v !== "number" || !Number.isFinite(v)) return false;
      if (abs) return cmp(Math.abs(v), value);
      return cmp(v, value);
    });
    return " ";
  });
  rest = rest.replace(/\band\b|&&/gi, " ");
  for (const token of rest.split(/[\s,;]+/).filter(Boolean)) {
    const range = token.match(/^(\d+)(?:-|\.\.)(\d+)$/);
    if (range) {
      tags.push([Number(range[1]), Number(range[2])]);
      continue;
    }
    if (/^\d+$/.test(token)) {
      tags.push([Number(token), Number(token)]);
      continue;
    }
    if (/[<>=|]/.test(token)) {
      error = `Cannot read "${token}": write a condition like |u| > 0.01`;
      continue;
    }
    const fn = words(token.toLowerCase());
    if (!fn) {
      error = `Unknown word "${token}"`;
      continue;
    }
    tests.push(fn);
  }
  if (tags.length) {
    const tagOf = fields.tag;
    tests.push((i) => {
      const t = tagOf(i);
      if (typeof t !== "number") return false;
      for (const [a, b] of tags) if (t >= a && t <= b) return true;
      return false;
    });
  }
  const test: Predicate | null =
    tests.length && !error
      ? (i) => {
          for (const t of tests) if (!t(i)) return false;
          return true;
        }
      : null;
  return { test, fields: used, error };
}
