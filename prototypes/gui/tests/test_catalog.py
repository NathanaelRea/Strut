"""Catalog filtering uses static hints, without executing user scripts."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strut_gui.engine.strut_cli import resolve_tcl, scan_tcl
from strut_gui.engine.strut_py import resolve_python, scan_python
from strut_gui.workspace import Catalog


class CatalogTest(TestCase):
    def setUp(self):
        self.state = Path(self.enterContext(TemporaryDirectory()))
        self.root = self.state / "models"
        self.root.mkdir()
        self.adapters = {
            ".tcl": ("tcl", scan_tcl, resolve_tcl),
            ".py": ("python", scan_python, resolve_python),
        }

    def catalog(self):
        return Catalog([self.root], self.state, self.adapters)

    def test_section_is_not_an_entry_and_cached_edges_survive_upgrade(self):
        section = self.root / "Ex9e.build.RCSection.Rect3D.tcl"
        section.write_text(
            "wipe; model BasicBuilder -ndm 3 -ndf 6\n# node 1 0 0 0\nsection Fiber 1 {}\n"
        )
        main = self.root / "main.tcl"
        main.write_text("model basic -ndm 2\nsource $nodes\n")
        nodes = self.root / "nodes.tcl"
        nodes.write_text("foreach n {1 2} {node $n 0 0}\n")
        catalog = self.catalog()
        catalog.refresh()
        catalog.observe(main, [(main, nodes, 2)], True, True)
        cached = json.loads(catalog.cache.read_text())
        for record in cached.values():
            del record["geometry"]
        catalog.cache.write_text(json.dumps(cached))
        rows = {r.name: r for r in self.catalog().refresh()}
        self.assertEqual(rows[section.name].role, "fragment")
        self.assertEqual(rows[main.name].role, "entry")
        self.assertEqual(rows[nodes.name].roots, [str(main)])

    def test_split_models_mesh_generators_and_python_aliases(self):
        for name, source in {
            "wall.tcl": 'model basic -ndm 2\nset command "block2D 2 2 1 1"\neval $command',
            "frame.tcl": "source init.tcl\nnode 1 0 0",
            "init.tcl": "model basic -ndm 2",
            "material.py": "from strut.opensees import *\nmodel('basic','-ndm',2)",
            "bridge.py": "from strut.opensees import model as start\nstart('basic','-ndm',2)\nimport geometry",
            "geometry.py": "from strut.opensees import node as point\npoint(1,0,0)",
            "bad.py": "invalid syntax",
        }.items():
            (self.root / name).write_text(source)
        rows = self.catalog().refresh()
        self.assertEqual(
            {r.name for r in rows if r.role == "entry"},
            {"wall.tcl", "bridge.py", "frame.tcl"},
        )
