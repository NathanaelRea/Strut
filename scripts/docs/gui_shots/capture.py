"""Regenerate the Strut GUI screenshots with a local GUI and Chromium."""

import argparse
import base64
import hashlib
import json
import os
import re
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, suppress
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from chromium import Chromium

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GUI = ROOT / "gui"
WORK = ROOT / ".local_data/gui/shots"
OUTPUT = ROOT / "docs/images/gui"


def find_chrome(override):
    if override:
        executable = shutil.which(str(Path(override).expanduser()))
        if executable:
            return str(Path(executable).resolve())
        raise ValueError(f"Chromium executable not found: {override}")
    for name in ("chromium", "chromium-browser", "google-chrome", "chrome"):
        if executable := shutil.which(name):
            return executable
    cache = Path.home() / ".cache/ms-playwright"
    for executable in sorted(cache.glob("chromium*/chrome-*/chrome"), reverse=True):
        if os.access(executable, os.X_OK):
            return str(executable)
    raise ValueError(
        "Chromium not found. Run uvx playwright install chromium or pass --chrome."
    )


def stop(process):
    # Solvers inherit the backend's group. Chromium's renderer and GPU
    # subprocesses inherit the browser's group.
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=8)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
    finally:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
    print(f"Stopped PID {process.pid} (exit {process.returncode})", flush=True)


def start_backend(stack, engine, roots, env):
    with (WORK / f"{engine}-backend.log").open("w") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-u",
                str(GUI / "serve.py"),
                "--port",
                "0",
                "--engine",
                "strut" if engine == "real" else engine,
                "--saved-runs",
                str(WORK / "runs"),
                *[arg for root in roots for arg in ("--root", str(root))],
            ],
            cwd=ROOT,
            env=env,
            start_new_session=True,
            stdout=subprocess.PIPE,
            stderr=log,
            bufsize=0,
        )
    stack.callback(process.stdout.close)
    stack.callback(stop, process)
    print(f"Started {engine} backend PID {process.pid}", flush=True)
    deadline = time.monotonic() + 60
    while select.select([process.stdout], [], [], max(0, deadline - time.monotonic()))[
        0
    ]:
        line = process.stdout.readline()
        if not line:
            break
        line = line.decode().strip()
        print(line, flush=True)
        if re.fullmatch(r"http://127\.0\.0\.1:\d+/", line):
            with urlopen(line + "api/meta", timeout=20) as response:
                return line, json.load(response)
    raise RuntimeError(
        f"Backend did not publish its URL. See {WORK / (engine + '-backend.log')}"
    )


def write_changed(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_bytes() != data:
        path.write_bytes(data)


def stage(scene, env):
    source = scene["script"]
    if scene["engine"] == "mock":
        return source, []
    if source in {"megatall", "megatall-plan"}:
        destination = WORK / "models" / source
        with tempfile.TemporaryDirectory(dir=WORK) as temporary:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.megatall_gui",
                    "--steps",
                    "120",
                    "--out-dir",
                    temporary,
                ],
                cwd=ROOT,
                env=env,
                check=True,
                stdout=subprocess.DEVNULL,
            )
            for path in Path(temporary).iterdir():
                if path.name == "README.txt":
                    continue
                write_changed(destination / path.name, path.read_bytes())
        return str(destination / "megatall_gui.tcl"), sorted(
            path
            for path in destination.iterdir()
            if path.suffix in {".tcl", ".json"} or path.name == "GMX.txt"
        )

    original = ROOT / source
    destination = (
        WORK
        / "models"
        / (
            scene["id"]
            if scene.get("expectFailure") or scene.get("endAfter")
            else original.stem
        )
    )
    inputs = []
    for relative in [original.name, *scene.get("inputs", [])]:
        data = (original.parent / relative).read_bytes()
        if relative == original.name and (end := scene.get("endAfter")):
            lines = data.splitlines(keepends=True)
            matches = [
                i for i, line in enumerate(lines) if line.strip() == end.encode()
            ]
            if len(matches) != 1:
                raise ValueError(f"Expected one {end!r} line in {original}")
            data = b"".join(lines[: matches[0] + 1])
        if relative == original.name and (marker := scene.get("insertErrorBefore")):
            key = marker.encode()
            if data.count(key) != 1:
                raise ValueError(f"Expected one error insertion marker in {original}")
            data = data.replace(key, b"invalidStructuralCommand\n" + key)
        if relative == original.name and (continuation := scene.get("continueWith")):
            data += b"\n" + (HERE / continuation).read_bytes()
        target = destination / relative
        write_changed(target, data)
        inputs.append(target)
        if relative == original.name:
            sidecar = original.with_suffix(".strut.json")
            if sidecar.is_file():
                staged = target.with_suffix(".strut.json")
                write_changed(staged, sidecar.read_bytes())
                inputs.append(staged)
    return str(destination / original.name), inputs


def fingerprint(scene, path, inputs, metadata):
    engine = metadata.get("engines", {}).get(Path(path).suffix, metadata.get("engine"))
    binary = engine.get("binary") if engine else None
    if binary and Path(binary).is_file():
        stat = Path(binary).stat()
        engine = {**engine, "binaryMtime": stat.st_mtime_ns, "binarySize": stat.st_size}
    value = {
        "path": path,
        "run": scene.get("run"),
        "engine": engine,
        "source": {
            str(file.relative_to(WORK)): hashlib.sha256(file.read_bytes()).hexdigest()
            for file in inputs
        },
    }
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def save_manifest(path, manifest):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    pending.replace(path)


def compile_driver():
    compiler = GUI / "web/node_modules/typescript/bin/tsc"
    if not compiler.is_file():
        raise RuntimeError(
            "TypeScript not found. Run pnpm --dir gui/web install --frozen-lockfile."
        )
    with tempfile.TemporaryDirectory(dir=WORK) as folder:
        command = [
            "node",
            str(compiler),
            "--project",
            str(HERE / "tsconfig.json"),
            "--outDir",
            folder,
        ]
        if subprocess.run(command, check=False).returncode:
            raise RuntimeError("Could not compile the screenshot driver")
        return (Path(folder) / HERE.relative_to(ROOT) / "drive.js").read_text(
            encoding="utf-8"
        )


def drive(browser, driver, scene, path, run_id, *, solve_only=False):
    payload = ", ".join(map(json.dumps, [scene, path, run_id, solve_only]))
    return browser.evaluate(
        f"(() => {{\n{driver}\nreturn driveScene({payload});\n}})()",
        timeout=scene.get("runTimeout", 900) + 180,
    )


def capture_motion(browser, scene, result, output):
    """Write one complete cycle as H.264, keeping the full workspace visible."""
    count = result["frameCount"]
    fps = 30 if scene["motion"] == "mode" else 20
    if not count:
        raise ValueError("No frames to animate")
    with tempfile.TemporaryDirectory(dir=WORK) as folder:
        frames = Path(folder)
        for index in range(count):
            browser.evaluate(f"window.shotFrame({index}, {count})")
            shot = browser.call("Page.captureScreenshot", format="png")
            (frames / f"{index:04}.png").write_bytes(base64.b64decode(shot["data"]))
        command = [
            "ffmpeg",
            "-v",
            "error",
            "-framerate",
            str(fps),
            "-i",
            str(frames / "%04d.png"),
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-crf",
            "16",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-y",
            str(frames / "clip.mp4"),
        ]
        if subprocess.run(command, check=False).returncode:
            raise RuntimeError("FFmpeg could not encode the animation")
        shutil.move(frames / "clip.mp4", output / (scene["id"] + ".mp4"))


def capture(args, scenes):
    start = time.monotonic()
    WORK.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        **{
            f"XDG_{name}_HOME": str(WORK / name.lower())
            for name in ("CACHE", "STATE", "DATA", "CONFIG")
        },
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    manifest_path = WORK / "captures.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    driver = compile_driver()
    executable = find_chrome(args.chrome or os.environ.get("CHROME"))
    staged = {}
    for scene in scenes:
        key = (
            scene["script"],
            scene.get("expectFailure", False),
            tuple(scene.get("inputs", [])),
            scene.get("continueWith"),
            scene.get("endAfter"),
        )
        if key not in staged:
            staged[key] = stage(scene, env)
        scene["staged"] = staged[key]

    with ExitStack() as stack:
        scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=WORK)))
        browser_log = stack.enter_context((WORK / "chromium.log").open("w"))
        browser = Chromium(executable, scratch / "profile", browser_log, args.gpu, env)
        stack.callback(browser.close)
        stack.callback(stop, browser.process)
        stack.callback(browser.quit)
        print(f"Started Chromium PID {browser.process.pid}", flush=True)
        backends = {}
        generated_this_capture = set()
        for scene in scenes:
            begun = time.monotonic()
            name = scene["id"]
            print(f"{name}: starting", flush=True)
            try:
                engine = "fake" if scene["engine"] == "mock" else scene["engine"]
                if engine not in backends:
                    roots = {
                        Path(path).parent for path, files in staged.values() if files
                    }
                    backends[engine] = start_backend(stack, engine, sorted(roots), env)
                url, metadata = backends[engine]
                path, inputs = scene["staged"]
                key = fingerprint(scene, path, inputs, metadata)
                saved = None
                if not args.rerun or key in generated_this_capture:
                    candidate = manifest.get(key)
                    if (
                        candidate
                        and (WORK / "runs" / candidate / "__gui_run.json").is_file()
                    ):
                        saved = candidate
                if scene.get("run"):
                    print(
                        f"{name}: {'reusing ' + saved if saved else 'running ' + scene['engine']}",
                        flush=True,
                    )
                flags = {"bench": 1, "theme": scene.get("theme", "dark")}
                if scene["engine"] == "mock":
                    flags["api"] = "mock"
                address = url + "?" + urlencode(flags)
                size = scene.get("window", [1600, 1000, 2])
                arguments = {k: v for k, v in scene.items() if k != "staged"}

                if scene.get("run") and not saved and scene["engine"] != "mock":
                    session = browser.new_page(address, size)
                    saved = drive(
                        browser, driver, arguments, path, None, solve_only=True
                    )["runId"]
                    manifest[key] = saved
                    save_manifest(manifest_path, manifest)
                    generated_this_capture.add(key)
                    browser.call(
                        "Target.disposeBrowserContext",
                        browser=True,
                        browserContextId=session,
                    )

                session = browser.new_page(address, size)
                result = drive(browser, driver, arguments, path, saved)
                if re.search(
                    r"(?:^|[\s(])(?:/(?:home|Users|tmp|var|opt|usr|mnt)/|[A-Za-z]:\\)",
                    result["body"],
                    re.MULTILINE,
                ):
                    raise ValueError("Visible text contains an absolute local path")
                settings = {}
                if result.get("crop"):
                    settings["clip"] = {**result["crop"], "scale": 1}
                image = browser.call("Page.captureScreenshot", format="png", **settings)
                (args.out / f"{name}.png").write_bytes(base64.b64decode(image["data"]))
                (WORK / f"{name}.txt").write_text(result["body"])
                if args.motion and scene.get("motion"):
                    capture_motion(browser, scene, result, args.out)
                browser.call(
                    "Target.disposeBrowserContext",
                    browser=True,
                    browserContextId=session,
                )
            except (OSError, RuntimeError, ValueError) as exc:
                raise RuntimeError(f"{name}: {exc}") from exc
            print(f"{name}: {time.monotonic() - begun:.1f}s", flush=True)
    print(f"Captured {len(scenes)} scenes in {time.monotonic() - start:.1f}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chrome")
    parser.add_argument(
        "--motion",
        action="store_true",
        help="Also encode animated scenes as MP4 using FFmpeg",
    )
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--only", action="append", metavar="SCENE")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    scenes = json.loads((HERE / "scenes.json").read_text())
    if args.list:
        for scene in scenes:
            print(f"{scene['id']}  {scene['title']}")
        return 0
    if args.only:
        unknown = set(args.only) - {scene["id"] for scene in scenes}
        if unknown:
            parser.error(f"Unknown scenes: {', '.join(sorted(unknown))}")
        scenes = [scene for scene in scenes if scene["id"] in args.only]
    try:
        capture(args, scenes)
    except (OSError, RuntimeError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
