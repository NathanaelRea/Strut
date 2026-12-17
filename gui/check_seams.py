"""Check GUI imports against the README seam rules."""

import ast
import posixpath
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGE = HERE / "strut_gui"
WEB = HERE / "web" / "src"
PYTHON_ALLOWED = {
    "serve": {"CHECKOUT", "PACKAGE_DIR", "database", "engine", "workspace", "http_api"},
    "domain": set(),
    "engine": {"domain", "engine"},
    "projects": set(),
    "section_plane": {"domain"},
    "workspace": {
        "CHECKOUT",
        "domain",
        "engine",
        "telemetry",
        "projects",
        "section_plane",
    },
    "telemetry": {"CHECKOUT", "domain", "database"},
    "http_api": {"domain", "workspace"},
    "tuning": set(),
}
# Leaf modules of plain constants that every other layer may import.
PYTHON_SHARED = {"tuning"}
BROWSER_SHARED = {"tuning.js"}
JS_IMPORT = re.compile(
    r"""\b(?:import\s*(?:\(\s*|[^;'"]*?\s+from\s+)?|"""
    r"""export\s*(?:\{[^}]*\}|\*(?:\s+as\s+\w+)?)\s+from\s+)['"]([^'"]+)['"]"""
)
JS_TOKEN = re.compile(
    r"""//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`"""
)


def python_violations():
    for path in sorted(PACKAGE.rglob("*.py")):
        relative = path.relative_to(PACKAGE)
        layer = relative.parts[0].removesuffix(".py")
        package = ["strut_gui", *relative.parts[:-1]]
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                imports = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                parent = package[: len(package) - node.level + 1] if node.level else []
                if node.module:
                    parent.append(node.module)
                imports = [".".join([*parent, alias.name]) for alias in node.names]
            else:
                continue
            for name in imports:
                module = name.split(".")
                forbidden = layer == "workspace" and module[0] in {"http", "subprocess"}
                if module[0] == "strut_gui" and len(module) > 1:
                    forbidden |= module[1] not in PYTHON_ALLOWED.get(layer, set()) and (
                        layer == "tuning" or module[1] not in PYTHON_SHARED
                    )
                    if module[1] == "engine" and layer not in {"engine", "serve"}:
                        forbidden |= module[2:] != ["Engine"] or not isinstance(
                            node, ast.ImportFrom
                        )
                if forbidden:
                    yield f"{path.relative_to(HERE)}:{node.lineno}: import {name}"


def browser_allowed(relative, imported, type_only=False):
    if type_only:
        if relative == "panels.ts":
            return imported == "state/app.js"
        if relative.startswith(("shell/", "features/")) and imported == "panels.js":
            return True
        if (
            relative.startswith(("features/", "ui/", "shell/"))
            and imported == "contract.js"
        ):
            return True
        if relative.startswith("features/") and imported == "features/registry.js":
            return True
    if relative == "main.ts":
        return True
    if imported in BROWSER_SHARED:
        return relative not in BROWSER_SHARED
    layer = relative.split("/")
    if layer[0] == "api":
        return imported == "contract.js"
    if layer[0] == "state":
        return imported == "contract.js" or imported.startswith("state/")
    if layer[0] in {"ui", "viewport"}:
        return imported.startswith(f"{layer[0]}/")
    if layer[0] == "shell":
        return imported.startswith(("ui/", "state/", "shell/"))
    if layer[0] == "features" and len(layer) >= 3:
        feature = layer[1]
        return imported.startswith(("ui/", "state/", f"features/{feature}/")) or (
            feature == "viewport" and imported == "viewport/renderer.js"
        )
    return False


def browser_violations():
    for path in sorted(WEB.rglob("*.ts")):
        relative = path.relative_to(WEB).as_posix()
        raw = path.read_text()
        source = JS_TOKEN.sub(
            lambda match: (
                " " * len(match[0]) if match[0].startswith(("//", "/*")) else match[0]
            ),
            raw,
        )
        code = JS_TOKEN.sub(lambda match: " " * len(match[0]), raw)
        for token in re.finditer(r"\b(?:import|export)\b", code):
            match = JS_IMPORT.match(source, token.start())
            if match is None:
                if relative != "main.ts" and re.match(
                    r"import\s*\(", code[token.start() :]
                ):
                    yield f"{relative}: nonliteral dynamic import"
                continue
            specifier = match[1]
            imported = posixpath.normpath(
                posixpath.join(posixpath.dirname(relative), specifier)
            )
            if not specifier.startswith(("./", "../")) or not browser_allowed(
                relative, imported, bool(re.match(r"import\s+type\b", match[0]))
            ):
                yield f"{relative}: import {specifier}"
        if relative.startswith(
            ("features/", "shell/", "ui/", "viewport/")
        ) and re.search(r"\bfetch\s*\(", code):
            yield f"{relative}: fetch call"
        if relative.startswith("state/"):
            forbidden = re.search(
                r"\b(?:fetch|XMLHttpRequest|document|window|HTMLElement|customElements|"
                r"localStorage|sessionStorage|requestAnimationFrame|cancelAnimationFrame)\b",
                code,
            )
            if forbidden:
                yield f"{relative}: state access to {forbidden[0]}"


def main():
    violations = [*python_violations(), *browser_violations()]
    if violations:
        print("\n".join(violations))
        return 1
    print("Import seams OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
