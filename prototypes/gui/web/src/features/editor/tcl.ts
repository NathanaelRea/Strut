// Tcl highlighting, one line at a time, to an HTML string. Stateless per line: a quoted string
// or comment continued onto the next line is not tracked (rare in OpenSees scripts).

const OPENSEES = new Set(
  (
    "model node element fix fixX fixY fixZ equalDOF equalDOF_Mixed rigidDiaphragm rigidLink mass " +
    "section fiber fibers patch layer uniaxialMaterial nDMaterial geomTransf beamIntegration pattern timeSeries load eleLoad " +
    "sp mp groundMotion imposedMotion imposedSupportMotion recorder constraints numberer system test algorithm integrator " +
    "analysis analyze eigen modalProperties modalDamping wipe wipeAnalysis loadConst setTime getTime nodeDisp nodeVel " +
    "nodeAccel nodeReaction nodeCoord nodeEigenvector nodeMass nodeBounds reactions eleResponse eleForce eleNodes " +
    "getNodeTags getEleTags rayleigh region block2D block3D damping print printModel printA printB remove reset " +
    "initialize domainChange record responseSpectrum basicDeformation basicForce basicStiffness sectionForce " +
    "sectionDeformation sectionStiffness testNorm testIter logFile database frictionModel limitCurve " +
    "hystereticBackbone stiffnessDegradation strengthDegradation unloadingRule mesh remesh setParameter parameter " +
    "addToParameter updateParameter sensitivityAlgorithm computeGradients sensNodeDisp version numIter systemSize " +
    "getLoadFactor setNodeCoord setNodeDisp setElementRayleighDampingFactors start stop defaultUnits loadPackage " +
    "build randomVariable probabilityDistribution performanceFunction findNodesWithID setCreep"
  ).split(" "),
);
const TCL = new Set(
  (
    "set unset proc if else elseif then for foreach while puts expr return source incr global upvar " +
    "list lappend lindex llength lrange lsort lsearch linsert lreplace lassign array string format scan open close gets " +
    "read file catch error break continue switch eval namespace info after exit append split join regexp regsub dict " +
    "variable uplevel clock concat package rename trace subst pwd cd glob flush seek tell fconfigure exec"
  ).split(" "),
);
const NUMBER = /^[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?$/;
const WORD_END = /[\s;[\]{}"$\\]/;

const esc = (s) => s.replace(/[&<>]/g, (c) => (c === "&" ? "&amp;" : c === "<" ? "&lt;" : "&gt;"));
const span = (cls, text) => `<span class="t-${cls}">${esc(text)}</span>`;

/** Length of a variable substitution starting at line[i] === "$", or 0. */
function variableAt(line, i) {
  const n = line.length;
  if (line[i + 1] === "{") {
    const close = line.indexOf("}", i + 2);
    return close < 0 ? n - i : close + 1 - i;
  }
  let j = i + 1;
  while (j < n && /[\w:]/.test(line[j])) j++;
  if (j === i + 1) return 0;
  if (line[j] === "(") {
    let depth = 0;
    for (let k = j; k < n; k++) {
      if (line[k] === "(") depth++;
      else if (line[k] === ")" && --depth === 0) return k + 1 - i;
    }
    return n - i;
  }
  return j - i;
}

/** Highlight one line of Tcl. */
export function highlightLine(line) {
  let out = "",
    i = 0,
    cmd = true;
  const n = line.length;
  while (i < n) {
    const ch = line[i];
    if (ch === " " || ch === "\t") {
      let j = i + 1;
      while (j < n && (line[j] === " " || line[j] === "\t")) j++;
      out += line.slice(i, j);
      i = j;
      continue;
    }
    if (cmd && ch === "#") {
      out += span("c", line.slice(i));
      break;
    }
    if (ch === ";" || ch === "[" || ch === "{") {
      out += span("p", ch);
      i++;
      cmd = true;
      continue;
    }
    if (ch === "]" || ch === "}") {
      out += span("p", ch);
      i++;
      cmd = false;
      continue;
    }
    if (ch === "\\") {
      out += span("e", line.slice(i, i + 2));
      i += 2;
      continue;
    }
    if (ch === "$") {
      const len = variableAt(line, i);
      if (len) {
        out += span("v", line.slice(i, i + len));
        i += len;
        cmd = false;
        continue;
      }
      out += "$";
      i++;
      continue;
    }
    if (ch === '"') {
      let j = i + 1,
        inner = "";
      out += '<span class="t-s">"';
      while (j < n && line[j] !== '"') {
        if (line[j] === "\\") {
          inner += esc(line.slice(j, j + 2));
          j += 2;
          continue;
        }
        if (line[j] === "$") {
          const len = variableAt(line, j);
          if (len) {
            inner += span("v", line.slice(j, j + len));
            j += len;
            continue;
          }
        }
        if (line[j] === "[") {
          // A command substitution inside a string: show the bracket and the command word.
          let k = j + 1;
          while (k < n && !WORD_END.test(line[k])) k++;
          const word = line.slice(j + 1, k);
          inner +=
            span("p", "[") +
            (OPENSEES.has(word) ? span("k", word) : TCL.has(word) ? span("b", word) : esc(word));
          j = k;
          continue;
        }
        inner += esc(line[j]);
        j++;
      }
      out += inner + (j < n ? '"' : "") + "</span>";
      i = Math.min(n, j + 1);
      cmd = false;
      continue;
    }
    let j = i;
    while (j < n && !WORD_END.test(line[j])) j++;
    if (j === i) {
      out += esc(ch);
      i++;
      continue;
    }
    const word = line.slice(i, j);
    const cls = NUMBER.test(word)
      ? "n"
      : cmd && OPENSEES.has(word)
        ? "k"
        : (cmd || word === "else" || word === "elseif" || word === "then") && TCL.has(word)
          ? "b"
          : /^-[A-Za-z]/.test(word)
            ? "f"
            : "";
    out += cls ? span(cls, word) : esc(word);
    cmd = false;
    i = j;
  }
  return out;
}

export const escapeHtml = esc;

const PYTHON = new Set(
  "and as assert async await break class continue def del elif else except False finally for from global if import in is lambda None nonlocal not or pass raise return True try while with yield".split(
    " ",
  ),
);
export function highlightPython(line) {
  const tokens =
    line.match(
      /#[^\n]*|"(?:\\.|[^"\\])*"?|'(?:\\.|[^'\\])*'?|[A-Za-z_]\w*|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|./gs,
    ) ?? [];
  return tokens
    .map((t) =>
      t.startsWith("#")
        ? span("c", t)
        : /^["']/.test(t)
          ? span("s", t)
          : PYTHON.has(t)
            ? span("b", t)
            : OPENSEES.has(t)
              ? span("k", t)
              : NUMBER.test(t)
                ? span("n", t)
                : esc(t),
    )
    .join("");
}
