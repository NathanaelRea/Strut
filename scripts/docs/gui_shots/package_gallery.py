"""Package the default screenshot suite as a portable offline gallery."""

import json
import re
from html import escape
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GALLERY = ROOT / "docs/images/gui"
ARCHIVE = ROOT / ".local_data/gui/shots/strut-gui-screenshots.zip"

HEADER = """<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Strut · Engineering workspace</title>
<style>
body{font:16px/1.5 system-ui,sans-serif;margin:4vw;color:#20262d;background:#f3f5f7}
h1{letter-spacing:-.04em;font-size:clamp(32px,4vw,56px);margin:0}
h2{margin:2em 0 .8em;border-top:1px solid #abb4bf;padding-top:.8em}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(460px,100%),1fr));gap:22px}
article{background:white;padding:12px;border:1px solid #d0d7df}
a{color:inherit;text-underline-offset:4px}
a:hover,a:focus-visible{color:#185bc9}
img,video{display:block;width:100%;object-fit:contain;aspect-ratio:16/10;background:#14181c}
h3{margin:12px 0 4px;font-size:16px}
p{color:#505966;font-size:14px}
</style>
<h1>Strut GUI</h1>
<p>Play the three loops or select a title to open its full-resolution screenshot.</p>
"""


def package():
    scenes = {s["id"]: s for s in json.loads((HERE / "scenes.json").read_text())}
    page = [HEADER]
    files = []
    for section in (GALLERY / "README.md").read_text().split("\n## ")[1:]:
        page.append(f"<h2>{escape(section.splitlines()[0])}</h2><section>")
        for name, caption in re.findall(
            r"^\| \[([\w-]+)\]\(\1\.png\) \| (.*?) \|$", section, re.MULTILINE
        ):
            scene = scenes.pop(name)
            title = escape(scene["title"])
            files.append(GALLERY / f"{name}.png")
            page.append("<article>")
            if scene.get("motion"):
                files.append(GALLERY / f"{name}.mp4")
                page.append(
                    f'<video controls loop muted playsinline aria-label="{title}" '
                    f'poster="{name}.png" src="{name}.mp4"></video>'
                )
            else:
                page.append(
                    f'<a href="{name}.png"><img loading="lazy" alt="{title}" src="{name}.png"></a>'
                )
            page.append(
                f'<h3><a href="{name}.png">{title}</a></h3><p>{escape(caption)}</p></article>'
            )
        page.append("</section>")
    if scenes:
        raise ValueError(f"Missing gallery entries: {', '.join(scenes)}")
    page.append("</html>")
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    pending = ARCHIVE.with_suffix(".tmp")
    try:
        with ZipFile(pending, "w") as archive:
            for path in files:
                archive.write(path, path.name)
            archive.writestr("index.html", "\n".join(page))
        pending.replace(ARCHIVE)
    finally:
        pending.unlink(missing_ok=True)
    print(ARCHIVE)


if __name__ == "__main__":
    package()
