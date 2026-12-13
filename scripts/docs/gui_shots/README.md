# Strut GUI screenshots

From the repository root, build the current UI and regenerate the [gallery](../../../docs/images/gui/README.md).

```sh
pnpm --dir gui/web install --frozen-lockfile
pnpm --dir gui/web build
uv run scripts/docs/gui_shots/capture.py --motion
uv run scripts/docs/gui_shots/package_gallery.py
```

The runner starts the GUI on an ephemeral loopback port and controls a clean Chromium browser over its DevTools pipe. It takes screenshots of the actual app. Every result in the gallery comes from Strut. The gallery combines full workspaces with direct Chromium crops of panels and dialogs. The runner stages fixtures, generates the mega-tall demonstration with 10 gravity steps and 120 transient steps, and stores browser and backend scratch data under `.local_data/gui/shots/`. It writes the PNGs to `docs/images/gui/`.

The first command after the web build captures the PNGs and three MP4 loops. The packaging command writes an offline gallery to `.local_data/gui/shots/strut-gui-screenshots.zip`. Extract the archive and open `index.html`. To generate just the stills, omit `--motion` and skip packaging.

## Requirements and flags

- Strut is selected by the existing GUI launcher in this order: `STRUT_BIN`, `build/strut/strut`, then `strut` on PATH. The Python scene also needs an interpreter that imports `strut.opensees`. The launcher checks the current environment and the environment associated with the `strut` launcher. Set `STRUT_PYTHON` to override it.
- Chromium is selected from `--chrome PATH`, `CHROME`, common Chromium and Chrome names on PATH, then the Playwright cache. Install it with `uvx playwright install chromium` if needed.
- Capture uses Node.js and the TypeScript compiler installed with the web dependencies. It compiles [drive.ts](drive.ts) in temporary storage before starting Chromium. Run `pnpm --dir gui/web exec tsc --project ../../scripts/docs/gui_shots/tsconfig.json --noEmit` to check the driver types.
- `--motion` requires FFmpeg with libx264. Scenes with `motion: "mode"` sample one 1.6-second cycle at 30 fps. Scenes with `motion: "playback"` seek every saved frame in order at 20 fps. Each frame comes from the GUI at the specified phase or load step, independently of capture latency.
- `--list` shows scene IDs and titles. `--only ID` selects a scene and can be repeated. `--out DIR` chooses the output directory.
- `--rerun` solves again even when a matching saved run exists. Otherwise, the tool fingerprints the staged entry and inputs, solver identity and capture options, and reopens matching saved results from `.local_data/gui/shots/runs/`. Model inspection, capture estimates and the modes calculation still use the solver as needed.
- SwiftShader provides software WebGL by default. For the optional hardware path, use `uv run scripts/gpu_guard.py -- uv run scripts/docs/gui_shots/capture.py --gpu`.

The three root README images are checked in. To refresh them, rebuild the web app and run the following command.

```sh
uv run scripts/docs/gui_shots/capture.py --only tower-systems --only tower-storeys --only fibre-section
```

The driver checks for the bundled IBM Plex Sans font and waits for frame requests, dock layout and finite animations to settle. Browser builds, measured run times and available disk space can change what appears in a capture.

## Add a scene

Add an object to [scenes.json](scenes.json). Run it with `--only` and open the PNG at full size. Check that the chosen field was captured, the playhead and result panel agree, and the model and labels fit inside the viewport.

This abbreviated example shows a light-theme shell result. The field override asks for shell stress history so the selected step has a recorded sample.

```json
{
  "id": "shell-resultants",
  "title": "Shell stress resultants across a loaded wall",
  "script": "tests/fixtures/multi_batch/shell_wall.tcl",
  "engine": "real",
  "run": {
    "threads": 4,
    "capture": {
      "preset": "standard",
      "quantities": {"shellStress": {"history": true}}
    }
  },
  "frame": 3,
  "view": {
    "style": "shaded",
    "viewportScalar": "shell",
    "elementScalar": {"field": "shellStress", "component": "1:N11"}
  },
  "selection": {"kind": "element", "tag": 33},
  "camera": {"view": "front", "projection": "orthographic", "zoomFactor": 0.82},
  "layout": {
    "tabs": {"right": "inspector"},
    "collapsed": {"right": false},
    "sizes": {"right": 360}
  },
  "theme": "light",
  "window": [1280, 720, 2]
}
```

- `script` is a repository path or the `megatall` generator entry. `inputs` lists additional files relative to the entry folder. A sibling `.strut.json` sidecar is copied automatically. `continueWith` appends a Tcl analysis stage from this directory to the staged entry. `endAfter` ends a staged copy after an exact, unique line, as in the static push in `plane-block-stress`. The original fixture stays intact. `megatall-plan` stages the same tower separately so the capture-plan scene shows an estimate before its first solve.
- Use `engine: "real"` for results. `fake` selects the backend fixture engine, and `mock` expects an in-browser fixture path. Identify synthetic scenes in their titles.
- Omit `run` for geometry-only scenes. `frame` can be a zero-based index, `"last"` or `"peak"` for peak nodal displacement magnitude. `mode` accepts a mode count and a one-based index.
- `units` sets the length, force, time and mass labels declared by the script. Values stay in the solver’s native unit system. `series` adds time histories to Plots. `responsePair` matches a recorded pair by its fields, labels or fibre ordinate.
- `view` uses the app's settings, including `solids`, `solidOpacity`, `clip`, `resultMode`, `colorMode`, `colorBy`, `diagram` and `reactions`. `visibility.hiddenTypes` lists element types and `visibility.isolatedGroups` lists group IDs or names. `selection.tag` accepts a numeric node or element tag, or a group or level ID or name.
- `camera.view` fits a named view. `position` and `target` use model coordinates. `zoom` sets CSS pixels per model unit at the target plane, while `zoomFactor` multiplies the fitted zoom. `layout` sets dock tabs, sizes and collapsed flags. `window` is CSS width, height and device scale factor. The default is 1600 × 1000 at 2×. A scene may use a fractional device scale.
- `crop` optionally takes a CSS selector or a rectangle with `x`, `y`, `width` and `height` in CSS pixels. Chromium captures the crop directly. `waitFor` can name visible text that marks a panel's ready state.
- `command` runs an app command. `click` takes an ordered list of CSS selectors. `clickText` then selects visible controls by `selector` and `text`, preferring an exact match before a substring match. See `material-response` for a chip and integration-point picker.
- `waitSelector` waits for a visible result such as a plotted curve. `reveal` scrolls that target into view before Chromium measures the crop. Use the actual result as the readiness signal so an empty chart cannot pass for a finished scene.
