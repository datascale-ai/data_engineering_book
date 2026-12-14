from __future__ import annotations

import importlib.util
from unittest import mock
import sys
import tempfile
import unittest
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "export_en_book_latex.py"


def load_exporter():
    spec = importlib.util.spec_from_file_location("export_en_book_latex", SCRIPT)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class ExportEnglishBookLatexTest(unittest.TestCase):
    def test_english_latex_exporter_uses_submission_nav_and_outputs(self):
        exporter = load_exporter()
        config = yaml.safe_load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"))

        items = exporter.prepare_latex_items(exporter.publishing_items_from_nav(exporter.find_en_nav(config)))
        paths = [item.path for item in items]

        self.assertEqual(exporter.OUT_TEX.name, "data_engineering_book_en_16k_latex.tex")
        self.assertEqual(exporter.OUT_PDF.name, "data_engineering_book_en_16k_latex.pdf")
        self.assertIn("preface.md", paths)
        self.assertIn("part14/p15_dataagent_semantic_nl2sql_agent.md", paths)
        self.assertIn("appendix_f_terminology_and_chinese_english_mapping.md", paths)
        self.assertNotIn("index.md", paths)
        self.assertNotIn("translation-status.md", paths)
        self.assertNotIn("translation-style-guide.md", paths)

    def test_english_latex_document_has_book_metadata_and_front_matter(self):
        exporter = load_exporter()
        stats = exporter.ExportStats()
        with tempfile.TemporaryDirectory() as tmpdir:
            assets = exporter.AssetManager(Path(tmpdir) / "latex_assets_en_test", stats)
            assets.reset()
            tex = exporter.build_latex_document(
                [exporter.NavItem("Preface", "preface.md", 1)],
                assets,
                stats,
            )

        self.assertIn(r"\title{Data Engineering for Large Foundation Models\\A Handbook}", tex)
        self.assertIn(r"\tableofcontents", tex)
        self.assertIn(r"\frontmatter", tex)
        self.assertIn(r"\mainmatter", tex)
        self.assertEqual(stats.files, 1)

    def test_english_latex_does_not_force_extra_page_before_each_markdown_unit(self):
        exporter = load_exporter()
        stats = exporter.ExportStats()
        with tempfile.TemporaryDirectory() as tmpdir:
            assets = exporter.AssetManager(Path(tmpdir) / "latex_assets_en_test", stats)
            assets.reset()
            tex = exporter.build_latex_document(
                [
                    exporter.NavItem("Chapter 1", "part1/ch01_data_change.md", 3),
                    exporter.NavItem("Chapter 2", "part1/ch02_quality_framework.md", 3),
                ],
                assets,
                stats,
            )
            chapter_body = exporter.build_latex_body(
                [exporter.NavItem("Chapter 1", "part1/ch01_data_change.md", 3)],
                assets,
                exporter.ExportStats(),
                Path(tmpdir),
            )

        self.assertNotIn(r"\cleardoublepage", tex)
        self.assertFalse(chapter_body.lstrip().startswith(r"\cleardoublepage"))
        self.assertGreaterEqual(tex.count(r"\chapter*{Chapter "), 2)

    def test_xelatex_compile_runs_from_tex_directory_for_relative_assets(self):
        exporter = load_exporter()

        with tempfile.TemporaryDirectory() as tmpdir:
            tex_dir = Path(tmpdir)
            tex_path = tex_dir / "sample.tex"
            pdf_path = tex_dir / "sample.pdf"
            tex_path.write_text(r"\documentclass{book}\begin{document}x\end{document}", encoding="utf-8")

            def fake_run(*args, **kwargs):
                pdf_path.write_bytes(b"%PDF-" + b"x" * 100_000)
                return mock.Mock(returncode=0, stdout="", stderr="")

            with mock.patch.object(exporter.shutil, "which", side_effect=lambda name: "/bin/xelatex" if name == "xelatex" else None):
                with mock.patch.object(exporter.subprocess, "run", side_effect=fake_run) as run:
                    exporter.compile_pdf(tex_path, pdf_path, timeout=30)

            self.assertEqual(run.call_args.kwargs["cwd"], tex_dir)

    def test_latex_asset_names_use_submission_unit_and_figure_number(self):
        exporter = load_exporter()
        item = exporter.NavItem("Project 2: Vertical-Domain Expert SFT (Legal)", "part14/p02_legal_sft.md", 3)

        self.assertEqual(exporter.latex_asset_prefix(item), "Xu-Project02")
        self.assertEqual(exporter.latex_asset_name(item, ".svg", 3), "Xu-Project02-Fig03.png")
        self.assertEqual(exporter.latex_asset_name(item, ".jpg", 12), "Xu-Project02-Fig12.jpg")

        chapter = exporter.NavItem("Chapter 1: The Data Revolution", "part1/ch01_data_change.md", 3)
        self.assertEqual(exporter.latex_asset_name(chapter, ".svg", 1), "Yu-Chap01-Fig01.png")

    def test_markdown_autolinks_are_preserved_in_latex(self):
        exporter = load_exporter()

        tex = exporter.inline_to_latex("<https://github.com/datascale-ai/data_engineering_book>")

        self.assertIn(r"\url{https://github.com/datascale-ai/data_engineering_book}", tex)

    def test_inline_code_allows_line_breaks_at_camel_case_boundaries(self):
        exporter = load_exporter()

        tex = exporter.inline_to_latex("`GopherRepetitionFilter`")

        self.assertIn(r"Gopher\allowbreak{}Repetition\allowbreak{}Filter", tex)

    def test_plain_text_allows_line_breaks_at_camel_case_boundaries(self):
        exporter = load_exporter()

        tex = exporter.inline_to_latex("ShareGPT4V")

        self.assertIn(r"Share\allowbreak{}GPT4\allowbreak{}V", tex)


if __name__ == "__main__":
    unittest.main()
