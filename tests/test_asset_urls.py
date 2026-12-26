"""Offline checks of asset URL functions without importing the WebUI or Gradio."""

import ast
import os
import re
import sys
import unittest
import urllib.parse
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
UI = ROOT / "modules/ui_gradio_extensions.py"
CANVAS = ROOT / "modules_forge/forge_canvas/canvas.py"


def load_functions(path, names, namespace):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in functions} != set(names):
        raise AssertionError(f"Missing asset functions in {path}")
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)  # noqa: S102
    return namespace


class AssetURLTests(unittest.TestCase):
    def namespace(self, subpath):
        shared = SimpleNamespace(
            cmd_opts=SimpleNamespace(subpath=subpath, theme=None),
            opts=SimpleNamespace(localization="None"),
        )
        return load_functions(UI, {"webpath", "javascript_html", "css_html"}, {
            "os": SimpleNamespace(path=SimpleNamespace(
                join=os.path.join, getmtime=lambda path: 123.0, exists=lambda path: False,
            )),
            "urllib": urllib,
            "util": SimpleNamespace(truncate_path=lambda path: path),
            "shared": shared,
            "script_path": "forge",
            "data_path": "forge",
            "localization": SimpleNamespace(localization_js=lambda language: ""),
            "scripts": SimpleNamespace(
                list_scripts=lambda directory, suffix: [SimpleNamespace(path=f"extensions/test script{suffix}")],
                list_files_with_name=lambda name: ["style.css"],
            ),
        })

    def test_webpath_root_and_subpath(self):
        for subpath, prefix in ((None, ""), ("", ""), ("/", ""), ("neo", "/neo"), ("/neo/", "/neo")):
            with self.subTest(subpath=subpath):
                webpath = self.namespace(subpath)["webpath"]
                self.assertEqual(webpath("javascript/test script.js"),
                                 f"{prefix}/gradio_api/file=javascript/test%20script.js?123.0")

    def test_webpath_normalizes_and_encodes_windows_paths(self):
        for subpath, prefix in ((None, ""), ("neo", "/neo")):
            with self.subTest(subpath=subpath):
                self.assertEqual(self.namespace(subpath)["webpath"](r"E:\Forge Neo\test#1&2.js"),
                                 f"{prefix}/gradio_api/file=E:/Forge%20Neo/test%231%262.js?123.0")

    def test_javascript_and_modules_use_subpath(self):
        for subpath, prefix in ((None, ""), ("neo", "/neo")):
            with self.subTest(subpath=subpath):
                markup = self.namespace(subpath)["javascript_html"]()
                urls = re.findall(r'src="([^"]+)"', markup)
                self.assertEqual(len(urls), 3)
                self.assertTrue(all(url.startswith(f"{prefix}/gradio_api/file=") for url in urls))
                self.assertIn('type="module"', markup)
                self.assertIn("extensions/test%20script.js?123.0", markup)

    def test_canvas_assets_reuse_webpath(self):
        tree = ast.parse(CANVAS.read_text(encoding="utf-8"))
        self.assertTrue(any(isinstance(node, ast.ImportFrom)
                            and node.module == "modules.ui_gradio_extensions"
                            and any(alias.name == "webpath" for alias in node.names)
                            for node in tree.body))
        for subpath, prefix in ((None, ""), ("neo", "/neo")):
            with self.subTest(subpath=subpath):
                namespace = self.namespace(subpath)
                namespace["canvas_js_root_path"] = "canvas files"
                load_functions(CANVAS, {"web_js", "web_css"}, namespace)
                self.assertIn(f'src="{prefix}/gradio_api/file=canvas%20files/canvas.js?123.0"',
                              namespace["web_js"]("canvas.js"))
                self.assertIn(f'href="{prefix}/gradio_api/file=canvas%20files/canvas.css?123.0"',
                              namespace["web_css"]("canvas.css"))

    def test_stylesheets_and_fonts_use_subpath(self):
        themes = ModuleType("modules.shared_gradio_themes")
        themes.resolve_var = lambda name: "#ffffff"
        for subpath, prefix in ((None, ""), ("neo", "/neo")):
            with self.subTest(subpath=subpath), patch.dict(sys.modules, {"modules.shared_gradio_themes": themes}):
                namespace = self.namespace(subpath)
                markup = namespace["javascript_html"]() + namespace["css_html"]()
                font_url = f"{prefix}/gradio_api/file=forge/modules/web/css/sourcesanspro.css?123.0"
                self.assertIn(f'href="{font_url}"', markup)
                self.assertIn(f'href="{prefix}/gradio_api/file=style.css?123.0"', markup)
                self.assertLess(markup.index(font_url), markup.index("file=style.css"))
                self.assertEqual(urllib.parse.urljoin(font_url, "../fonts/sourcesanspro/01.woff2"),
                                 f"{prefix}/gradio_api/file=forge/modules/web/fonts/sourcesanspro/01.woff2")

    def test_static_css_has_no_root_bound_font_import(self):
        css = (ROOT / "style.css").read_text(encoding="utf-8")
        self.assertNotIn("sourcesanspro.css", css)


if __name__ == "__main__":
    unittest.main()
