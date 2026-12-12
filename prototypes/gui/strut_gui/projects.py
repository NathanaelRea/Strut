"""Immutable inputs for parameter studies and portable run archives."""

import json
import os
import re
from hashlib import sha256
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile


def unit_labels(units):
    if units is None:
        return None
    keys = ("length", "force", "time", "mass")
    if not isinstance(units, dict) or any(
        k not in keys or not isinstance(v, str) or len(v) > 64 for k, v in units.items()
    ):
        raise ValueError("Invalid run units")
    return {k: units.get(k, "") for k in keys}


def study_script(script, parameters):
    """Use a sibling so relative source paths still resolve during preview and run."""
    if parameters is None or parameters == {}:
        return script
    if not isinstance(parameters, dict):
        raise TypeError("Expected numeric study parameters")
    raw = script.read_bytes()
    for key, value in parameters.items():
        if (
            not re.fullmatch(r"[a-zA-Z_]\w*", key, re.ASCII)
            or type(value) not in (int, float)
            or not isfinite(float(str(value)))
        ):
            raise ValueError("Expected named, finite numeric study parameters")
        token = ("{{" + key + "}}").encode()
        if token not in raw:
            raise ValueError(f"Missing template token {token.decode()}")
        raw = raw.replace(token, str(value).encode())
    if re.search(rb"\{\{[a-zA-Z_]\w*\}\}", raw):
        raise ValueError("Unresolved study parameter")
    with NamedTemporaryFile(
        dir=script.parent, prefix=".strut-study-", suffix=script.suffix, delete=False
    ) as stream:
        try:
            stream.write(raw)
            stream.flush()
        except OSError:
            os.unlink(stream.name)
            raise
        return Path(stream.name)


def snapshot(run, script, dependencies, capture, parameters):
    """Record only catalog dependencies and literal input paths inside the project."""
    root = run.script.parent
    paths = {Path(p).resolve() for p in dependencies}
    sidecar = run.script.with_suffix(".strut.json")
    if sidecar.is_file():
        paths.add(sidecar.resolve())
    raw = script.read_bytes()
    for match in re.finditer(rb"""-filePath["']?[\s,]+["'{]?([^\s"'{},)]+)""", raw):
        path = (root / os.fsdecode(match[1])).resolve()
        if path.is_file():
            paths.add(path)
    provenance = {
        "engine": run.engine_info,
        "scriptHash": sha256(raw).hexdigest(),
        "parameters": parameters or {},
        "capture": capture,
        "dependencies": [],
        "omitted": [],
    }
    directory = run.workdir / "__gui_inputs"
    directory.mkdir()
    (directory / run.script.name).write_bytes(raw)
    for path in sorted(paths):
        if path == run.script:
            continue
        if not path.is_relative_to(root) or not path.is_file():
            provenance["omitted"].append(str(path))
            continue
        name = path.relative_to(root)
        target = directory / name
        target.parent.mkdir(parents=True, exist_ok=True)
        digest = sha256()
        with path.open("rb") as source, target.open("xb") as dest:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
                dest.write(chunk)
        provenance["dependencies"].append(
            {"path": name.as_posix(), "sha256": digest.hexdigest()}
        )
    return provenance


def project_archive(run, manifest, stream):
    with ZipFile(stream, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        archive.writestr(f"{run.run_id}/__gui_run.json", manifest)
        for path in run.workdir.rglob("*"):
            if (
                path.is_symlink()
                or not path.is_file()
                or path == run.workdir / "__gui_run.json"
            ):
                continue
            archive.write(
                path, f"{run.run_id}/{path.relative_to(run.workdir).as_posix()}"
            )
        archive.writestr("project.json", json.dumps(run.info(), indent=2))
