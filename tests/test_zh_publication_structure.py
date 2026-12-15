from __future__ import annotations

import base64
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import export_ustc_press_submission_package as ustc_export
import export_zh_book_latex as zh_export


def flatten_nav(items):
    for item in items:
        if isinstance(item, str):
            yield item
        elif isinstance(item, dict):
            for value in item.values():
                if isinstance(value, str):
                    yield value
                elif isinstance(value, list):
                    yield from flatten_nav(value)


class ChinesePublicationStructureTest(unittest.TestCase):
    def setUp(self):
        self.config = yaml.safe_load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"))
        self.zh_nav = next(
            lang["nav"]
            for lang in self.config["plugins"][2]["i18n"]["languages"]
            if lang["locale"] == "zh"
        )

    def test_all_chinese_chapter_files_are_in_mkdocs_nav(self):
        chapter_paths = sorted(
            path.relative_to(ROOT / "docs/zh").as_posix()
            for path in (ROOT / "docs/zh").glob("part*/ch*.md")
        )
        nav_paths = set(flatten_nav(self.zh_nav))

        missing = [path for path in chapter_paths if path not in nav_paths]

        self.assertEqual(missing, [])

    def test_all_chinese_chapter_files_are_in_book_index(self):
        index_text = (ROOT / "docs/zh/index.md").read_text(encoding="utf-8")
        chapter_paths = sorted(
            path.relative_to(ROOT / "docs/zh").as_posix()
            for path in (ROOT / "docs/zh").glob("part*/ch*.md")
        )

        missing = [path for path in chapter_paths if f"]({path})" not in index_text]

        self.assertEqual(missing, [])

    def test_chinese_chapter_numbers_are_unique(self):
        seen: dict[int, str] = {}
        duplicates: list[tuple[int, str, str]] = []

        for path in sorted((ROOT / "docs/zh").glob("part*/ch*.md")):
            lines = path.read_text(encoding="utf-8-sig").splitlines()
            first_line = next((line for line in lines if line.startswith("# ")), "")
            match = re.search(r"第(\d+)章", first_line)
            self.assertIsNotNone(match, f"{path} missing chapter number in title")
            chapter_no = int(match.group(1))
            rel = path.relative_to(ROOT).as_posix()
            if chapter_no in seen:
                duplicates.append((chapter_no, seen[chapter_no], rel))
            else:
                seen[chapter_no] = rel

        self.assertEqual(duplicates, [])

    def test_chinese_export_covers_use_the_chinese_title_page_authors(self):
        expected = (
            "於俊、陈长汶、于璠、王聪、骆阳、张然、杜文卓、徐鑫、王柯、汪志立、"
            "刘中一、曹旭宏、穆冠霖、刘冠钧、邹越峰、徐麟、陈新宇、陈凤欣、李轩、"
            "赵功鹏、王灿、赵凤、余烨、高放、梁家恩、黄伟、刘升平、刘青松、孙见青"
        )
        stats = zh_export.ExportStats()

        self.assertEqual(zh_export.chinese_book_authors(), expected)
        self.assertIn(expected, zh_export.latex_preamble(stats))
        self.assertIn(expected, ustc_export.ustc_preamble(stats))
        self.assertIn(expected, ustc_export.build_wrapper([], stats))

        for rendered in (
            zh_export.latex_preamble(stats),
            ustc_export.ustc_preamble(stats),
            ustc_export.build_wrapper([], stats),
        ):
            self.assertNotRegex(rendered, r"Gongpeng Zhao|Feng Zhao|Ye Yu|Fang Gao")

    def test_image_detection_does_not_require_pillow(self):
        png_data = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            image_path = Path(tmpdir) / "pixel.png"
            image_path.write_bytes(png_data)
            with mock.patch.dict(sys.modules, {"PIL": None}):
                self.assertEqual(zh_export.detect_image_suffix(image_path), ".png")
                self.assertEqual(ustc_export.en_latex.detect_image_suffix(image_path), ".png")

    def test_ustc_toc_reserves_space_for_four_digit_page_numbers(self):
        preamble = ustc_export.ustc_preamble(zh_export.ExportStats())

        self.assertIn(r"\renewcommand{\@pnumwidth}{3em}", preamble)
        self.assertIn(r"\renewcommand{\@tocrmarg}{4em}", preamble)

    def test_ustc_toc_stops_at_numbered_section_level(self):
        preamble = ustc_export.ustc_preamble(zh_export.ExportStats())

        self.assertIn(r"\setcounter{tocdepth}{1}", preamble)
        self.assertNotIn(r"\setcounter{tocdepth}{2}", preamble)

    def test_ustc_toc_excludes_unnumbered_functional_headings(self):
        numbered_headings = (
            (
                "## 17.1 为什么合成数据可能削弱模型能力",
                ROOT / "docs/zh/part5/ch17_quality.md",
            ),
            ("## 1. 背景与目标", ROOT / "docs/zh/part14/p01_mini_c4.md"),
            (
                "## A.1 使用说明",
                ROOT / "docs/zh/appendix_a_tools_and_frameworks_quick_reference.md",
            ),
        )
        functional_headings = (
            "## 摘要",
            "## 关键词",
            "## 问题范围",
            "## 本章小结",
            "## 参考文献",
            "## 本篇定位",
        )

        for heading, source_file in numbered_headings:
            self.assertIn(
                r"\addcontentsline{toc}{section}",
                ustc_export.ustc_render_heading(heading, source_file),
            )
        for heading in functional_headings:
            rendered = ustc_export.ustc_render_heading(
                heading,
                ROOT / "docs/zh/part5/ch17_quality.md",
            )
            self.assertIn(r"\ustcsection", rendered)
            self.assertNotIn(r"\addcontentsline", rendered)

        chapter_template = ustc_export.ustc_render_heading(
            "## 1. 基本信息",
            ROOT / "docs/zh/part11/ch36_compliance_framework_and_governance.md",
        )
        self.assertIn(r"\ustcsection", chapter_template)
        self.assertNotIn(r"\addcontentsline", chapter_template)

    def test_ustc_afterword_uses_only_the_formal_chapter_title(self):
        afterword = zh_export.NavItem(title="卷末：后记", path="afterword.md", level=1)
        chapter = zh_export.NavItem(
            title="第 17 章：合成数据质量控制与模型坍缩",
            path="part5/ch17_synthetic_data_risks.md",
            level=1,
        )

        self.assertEqual(ustc_export.ustc_render_source_header(afterword), "")
        self.assertIn("第 17 章", ustc_export.ustc_render_source_header(chapter))

    def test_ustc_submission_includes_complete_front_matter_in_publication_order(self):
        nav_items = zh_export.flatten_nav(zh_export.find_zh_nav(self.config))

        paths = [item.path for item in ustc_export.submission_items(nav_items)]
        body_start = paths.index("part1/index.md")

        self.assertEqual(
            paths[:body_start],
            [
                "author_affiliations.md",
                "online_resources.md",
                "preface.md",
                "acknowledgments.md",
                "competing_interests.md",
                "ethics_approval.md",
                "contributors.md",
                "abbreviations.md",
            ],
        )

    def test_ustc_contents_follows_ethics_and_precedes_contributors_and_abbreviations(self):
        paths = [
            Path("01-author-affiliations.tex"),
            Path("02-online-resources.tex"),
            Path("03-preface.tex"),
            Path("04-acknowledgments.tex"),
            Path("05-competing-interests.tex"),
            Path("06-ethics-approval.tex"),
            Path("07-contributors.tex"),
            Path("08-abbreviations.tex"),
            Path("09-part1-index.tex"),
        ]

        wrapper = ustc_export.build_wrapper(paths, zh_export.ExportStats())

        self.assertLess(wrapper.index("06-ethics-approval.tex"), wrapper.index(r"\tableofcontents"))
        self.assertLess(wrapper.index(r"\tableofcontents"), wrapper.index("07-contributors.tex"))
        self.assertLess(wrapper.index("07-contributors.tex"), wrapper.index("08-abbreviations.tex"))
        self.assertLess(wrapper.index("08-abbreviations.tex"), wrapper.index(r"\mainmatter"))

    def test_publication_captions_are_centered_in_chinese_latex(self):
        stats = zh_export.ExportStats()
        assets = zh_export.AssetManager(ROOT / "output" / "test-caption-assets", stats)
        source = ROOT / "docs" / "zh" / "part1" / "ch02_quality_framework.md"
        markdown = "\n\n".join(
            [
                "*图 2-1：生命周期视角下的多维度质量分层架构*",
                "*表2-1：四阶段质量目标演变矩阵*",
                "*代码清单P06-1：流程示例*",
            ]
        )

        rendered = zh_export.markdown_to_latex(markdown, source, assets, stats, ROOT / "output")

        self.assertEqual(rendered.count(r"\begin{bookcaption}"), 3)
        self.assertEqual(rendered.count(r"\end{bookcaption}"), 3)
        self.assertNotIn(r"\emph{图 2-", rendered)
        self.assertNotIn(r"\emph{表2-", rendered)
        self.assertNotIn(r"\emph{代码清单P06-", rendered)


if __name__ == "__main__":
    unittest.main()
