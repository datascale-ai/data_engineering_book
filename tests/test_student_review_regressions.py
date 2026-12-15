from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import final_publication_audit, publish_lint


def read(relative_path: str) -> str:
    return (ROOT / relative_path).read_text(encoding="utf-8")


class StudentReviewRegressionTests(unittest.TestCase):
    def test_p04_does_not_describe_timeout_only_execution_as_a_sandbox(self) -> None:
        zh = read("docs/zh/part14/p04_synthetic_textbook.md")
        en = read("docs/en/part14/p04_synthetic_textbook.md")

        self.assertIn("限时子进程验证", zh)
        self.assertNotIn("在沙箱里执行", zh)
        self.assertIn("timeout-limited subprocess validation", en)
        self.assertNotIn("execute them in a sandbox", en)


    def test_p11_states_recipe_and_scale_limits(self) -> None:
        zh = read("docs/zh/part14/p11_mini_deepseek.md")
        en = read("docs/en/part14/p11_mini_deepseek.md")

        self.assertIn("128K", zh)
        self.assertIn("自定义工程配比", zh)
        self.assertIn("按文档数近似采样", zh)
        self.assertNotIn("150K 左右", zh)
        self.assertNotIn("精确抽样", zh)
        self.assertNotIn("只需要替换底层数据源集群与算力节点", zh)

        self.assertIn("128K", en)
        self.assertIn("custom engineering mixture", en)
        self.assertIn("document-count approximation", en)
        self.assertNotIn("approximately 150K", en)
        self.assertNotIn("precise sampling according to", en)


    def test_ch44_distinguishes_evidence_from_hypotheses(self) -> None:
        zh = read("docs/zh/part13/ch44_pretrain_recipes.md")
        en = read("docs/en/part13/ch44_pretrain_recipes.md")

        self.assertIn("示意性假设", zh)
        self.assertIn("未经对照实验验证", zh)
        self.assertNotIn("对比实验表明", zh)
        self.assertNotIn("确定因果关系", zh)
        self.assertIn("illustrative hypothesis", en)
        self.assertIn("not established by controlled experiments", en)


    def test_ch44_figure_and_table_metadata_match_the_content(self) -> None:
        zh = read("docs/zh/part13/ch44_pretrain_recipes.md")

        self.assertIn("主流开源大模型数据透明度光谱 (6 行 × 6 列)", zh)
        self.assertIn("四模型数据组成饼图对比", zh)
        self.assertNotIn("三模型数据组成饼图对比", zh)


    def test_unicode_sanitization_preserves_legitimate_join_controls(self) -> None:
        zh = read("docs/zh/part10/ch35_security_permission_collaboration.md")
        en = read("docs/en/part10/ch35_security_permission_collaboration.md")

        self.assertIn("按字段类型、语言和载体", zh)
        self.assertIn("确认属于异常载荷时才删除", zh)
        self.assertNotIn("检测并移除零宽空格", zh)
        self.assertIn("field type, language, and medium", en)
        self.assertIn("remove them only when", en)


    def test_ch40_complete_json_example_is_arithmetically_closed(self) -> None:
        zh = read("docs/zh/part12/ch40_visual_document_table_data_engineering.md")
        en = read("docs/en/part12/ch40_visual_document_table_data_engineering.md")

        self.assertIn('"Total_Cost": 58.96', zh)
        self.assertIn('"Total_Cost": 58.96', en)
        self.assertIn("两行明细构成可独立校验的完整示例", zh)
        self.assertIn("two line items form a self-contained, verifiable example", en)


    def test_project_context_and_nonproduction_labels_are_preserved(self) -> None:
        p09 = read("docs/zh/part14/p09_privacy_pipeline.md")
        p10 = read("docs/zh/part14/p10_flywheel.md")
        p12 = read("docs/zh/part14/p12_r1_reasoning_flywheel.md")

        self.assertIn("生产、课程教学、科研实验或公开复现环境", p09)
        self.assertIn("演示型原型", p09)
        self.assertIn("非生产示例", p09)
        self.assertIn("教学型最小参考实现", p10)
        self.assertIn("离线教学基线", p10)
        self.assertIn("教学化 R1 推理数据飞轮", p12)


    def test_part14_uses_monograph_style_project_framing(self) -> None:
        index = read("docs/zh/part14/index.md")
        project_files = sorted((ROOT / "docs/zh/part14").glob("p*.md"))
        projects = "\\n".join(path.read_text(encoding="utf-8") for path in project_files)

        self.assertIn("项目目标与交付物", index)
        self.assertIn("验收指标", index)
        self.assertNotIn("项目目标与读者收获", projects)
        self.assertNotIn("实验或验收指标", projects)
        self.assertNotIn("读者完成本章后", projects)
        self.assertNotIn("完成本项目后，应能", projects)


    def test_p04_is_framed_as_a_training_data_factory(self) -> None:
        p04 = read("docs/zh/part14/p04_synthetic_textbook.md")

        self.assertIn("合成数学与代码数据工厂", p04)
        self.assertIn("课程化训练数据资产", p04)
        self.assertNotIn("教材", p04)


    def test_mechanical_monograph_replacements_are_removed(self) -> None:
        appendix_a = read("docs/zh/appendix_a_tools_and_frameworks_quick_reference.md")
        appendix_f = read("docs/zh/appendix_f_terminology_and_chinese_english_mapping.md")
        ch41 = read("docs/zh/part12/ch41_visual_reasoning_tool_data_engineering.md")

        self.assertIn("工具调研记录至少应包含表 A-1 所列字段", appendix_a)
        self.assertNotIn("后续流程明确区分", appendix_a)
        self.assertIn("本附录收录全书反复出现", appendix_f)
        self.assertNotIn("研究学者", appendix_f)
        self.assertNotIn("示意性示例", ch41)
        self.assertNotIn("示意示例", ch41)


    def test_p01_names_the_ray_api_that_the_example_uses(self) -> None:
        zh = read("docs/zh/part14/p01_mini_c4.md")
        en = read("docs/en/part14/p01_mini_c4.md")

        self.assertIn("Ray Core 任务 API", zh)
        self.assertIn("Ray Core task API", en)

    def test_batch3_uses_monograph_headings(self) -> None:
        batch3_paths = [
            "docs/zh/part7/index.md",
            "docs/zh/part7/ch21_rag_pipeline.md",
            "docs/zh/part7/ch22_multimodal_rag_visual_retrieval.md",
            "docs/zh/part7/ch23_online_feedback_knowledge_update.md",
            "docs/zh/part8/index.md",
            "docs/zh/part8/ch24_dataops_flywheel_team.md",
            "docs/zh/part8/ch25_data_versioning_experiment_tracking.md",
            "docs/zh/part8/ch26_data_platform_observability.md",
            "docs/zh/part9/index.md",
            "docs/zh/part9/ch27_data_catalog_and_metadata_governance.md",
            "docs/zh/part9/ch28_data_productization_and_data_contracts.md",
            "docs/zh/part9/ch29_data_valuation_and_reuse.md",
            "docs/zh/part9/ch30_internal_data_market_and_sharing_governance.md",
        ]
        forbidden_headings = (
            "## 学习目标",
            "## 本篇学习目标",
            "## 读者前置知识",
            "## 建议阅读顺序",
            "## 场景引入",
            "## 章节导读",
        )

        for path in batch3_paths:
            content = read(path)
            for heading in forbidden_headings:
                self.assertNotIn(heading, content, f"{path} still contains {heading}")

    def test_batch3_removes_reader_directed_checklist_labels(self) -> None:
        ch21 = read("docs/zh/part7/ch21_rag_pipeline.md")
        ch27 = read("docs/zh/part9/ch27_data_catalog_and_metadata_governance.md")

        self.assertIn("工程检查清单", ch21)
        self.assertNotIn("帮助读者", ch21)
        self.assertNotIn("Checklist", ch21)
        self.assertIn("数据资产治理检查清单", ch27)
        self.assertNotIn("Checklist", ch27)


    def test_batch2_uses_monograph_section_labels(self) -> None:
        chapters = [
            f"docs/zh/part{part}/ch{chapter:02d}_{slug}.md"
            for part, chapter, slug in [
                (4, 12, "sft"),
                (4, 13, "preference"),
                (4, 14, "qa"),
                (5, 15, "data_synthesis"),
                (5, 16, "distillation"),
                (5, 17, "quality"),
                (6, 18, "cot"),
                (6, 19, "tool"),
                (6, 20, "agent"),
            ]
        ]

        for path in chapters:
            with self.subTest(path=path):
                text = read(path)
                self.assertNotIn("\n## 学习目标\n", text)
                self.assertNotIn("\n## 章前导读\n", text)
                self.assertNotIn("\n- 能够", text)

        for part in (4, 5, 6):
            text = read(f"docs/zh/part{part}/index.md")
            with self.subTest(part=part):
                self.assertNotIn("## 本篇学习目标", text)
                self.assertNotIn("## 读者前置知识", text)
                self.assertNotIn("## 建议阅读顺序", text)

        ch20 = read("docs/zh/part6/ch20_agent.md")
        part6 = read("docs/zh/part6/index.md")
        zh_index = read("docs/zh/index.md")
        mkdocs = read("mkdocs.yml")
        self.assertIn("# 第20章：Agent 记忆与多轮交互数据", ch20)
        self.assertIn("第20章：Agent 记忆与多轮交互数据", part6)
        self.assertIn("第20章：Agent 记忆与多轮交互数据", zh_index)
        self.assertIn("第20章：Agent 记忆与多轮交互数据", mkdocs)
        self.assertNotIn("第20章：Agent记忆与多轮交互数据", zh_index)
        self.assertNotIn("第20章：Agent记忆与多轮交互数据", mkdocs)


    def test_batch4_uses_monograph_headings(self) -> None:
        batch4_paths = [
            "docs/zh/part10/index.md",
            "docs/zh/part10/ch31_agent_architecture.md",
            "docs/zh/part10/ch32_auto_collection_parsing_cleaning.md",
            "docs/zh/part10/ch33_labeling_synthesis_evaluation.md",
            "docs/zh/part10/ch34_dataops_agent.md",
            "docs/zh/part10/ch35_security_permission_collaboration.md",
            "docs/zh/part11/index.md",
            "docs/zh/part11/ch36_compliance_framework_and_governance.md",
            "docs/zh/part11/ch37_federated_learning_and_privacy_preserving_technologies.md",
        ]
        forbidden_headings = (
            "## 学习目标",
            "## 学习目标（Learning Objectives）",
            "## 本篇学习目标",
            "## 读者前置知识",
            "## 建议阅读顺序",
            "## 场景引入",
        )

        for path in batch4_paths:
            content = read(path)
            for heading in forbidden_headings:
                self.assertNotIn(heading, content, f"{path} still contains {heading}")

    def test_batch4_uses_engineering_checklists(self) -> None:
        for chapter in range(31, 36):
            path = next(
                (ROOT / "docs" / "zh" / "part10").glob(f"ch{chapter}_*.md")
            )
            content = path.read_text(encoding="utf-8")
            self.assertIn("检查清单", content, f"{path} lacks an engineering checklist")
            self.assertNotIn("Checklist：", content, f"{path} retains a mixed-language heading")

        ch34 = read("docs/zh/part10/ch34_dataops_agent.md")
        self.assertIn("数据供给异常的自动分析方法", ch34)
        self.assertNotIn("数据供给异常异常", ch34)


    def test_batch5_uses_monograph_headings(self) -> None:
        batch5_paths = list((ROOT / "docs" / "zh" / "part12").glob("*.md"))
        batch5_paths += list((ROOT / "docs" / "zh" / "part13").glob("*.md"))
        forbidden = (
            "学习目标",
            "场景引入",
            "开篇问题场景",
            "篇前导读",
            "## 阅读顺序",
        )

        for path in batch5_paths:
            headings = [
                line for line in path.read_text(encoding="utf-8").splitlines()
                if line.startswith("#")
            ]
            for heading in headings:
                for phrase in forbidden:
                    self.assertNotIn(phrase, heading, f"{path} still contains {heading}")

    def test_ch43_has_one_chapter_summary(self) -> None:
        ch43 = read("docs/zh/part12/ch43_reasoning_trace_compression_data_engineering.md")
        self.assertEqual(ch43.count("## 本章小结"), 1)
        self.assertNotIn("## 43.10 小结", ch43)

    def test_batch5_evidence_strength_is_bilingual(self) -> None:
        zh44 = read("docs/zh/part13/ch44_pretrain_recipes.md")
        en44 = read("docs/en/part13/ch44_pretrain_recipes.md")
        zh47 = read("docs/zh/part13/ch47_vlm_data_recipes.md")
        en47 = read("docs/en/part13/ch47_vlm_data_recipes.md")

        self.assertIn("不能在缺少对照实验时归因于单一因素", zh44)
        self.assertIn("cannot be attributed to a single cause", en44)
        self.assertIn("不能只由参数规模或架构名称解释", zh47)
        self.assertIn("cannot be explained solely by parameter count", en47)


    def test_appendices_and_afterword_use_monograph_style(self) -> None:
        afterword = read("docs/zh/afterword.md")
        afterword_en = read("docs/en/afterword.md")
        appendix_g = read("docs/zh/appendix_g_datagallery_note.md")
        appendix_h = read("docs/zh/appendix_h_mindspore_note.md")

        self.assertTrue(afterword.startswith("# 卷末：后记\n"))
        self.assertNotIn("后记与使用说明", afterword)
        self.assertNotIn("## 三、阅读路径", afterword)
        self.assertEqual(afterword.count("\n## "), 3)
        self.assertIn("## 一、从“模型中心”回到数据工程", afterword)
        self.assertIn("## 二、本书希望留下的工程判断", afterword)
        self.assertIn("## 三、仍在演进的数据工程", afterword)
        self.assertNotIn("## 四、", afterword)
        self.assertTrue(afterword_en.startswith("# Closing Volume: Afterword\n"))
        self.assertNotIn("Afterword and Use Guide", afterword_en)
        self.assertNotIn("## III. Reading Paths", afterword_en)
        self.assertEqual(afterword_en.count("\n## "), 3)
        self.assertIn("## I. From Model-Centric Development Back to Data Engineering", afterword_en)
        self.assertIn("## II. The Engineering Judgments This Book Seeks to Leave", afterword_en)
        self.assertIn("## III. Data Engineering in Continued Evolution", afterword_en)
        self.assertNotIn("## IV.", afterword_en)
        self.assertIn("系统性技术专著", afterword)
        self.assertNotIn("系统性教材", afterword)
        self.assertNotIn("读者完全可以", afterword)
        self.assertIn("https://gitcode.com/datagallery", appendix_g)
        self.assertIn("https://www.mindspore.cn/", appendix_h)
        self.assertIn("r2.10.0", appendix_h)

    def test_batch8_titles_and_reference_metadata_are_consistent(self) -> None:
        zh_index = read("docs/zh/index.md")
        mkdocs = read("mkdocs.yml")
        ch02_zh = read("docs/zh/part1/ch02_quality_framework.md")
        ch02_en = read("docs/en/part1/ch02_quality_framework.md")
        ch05_zh = read("docs/zh/part2/ch05_cleaning_dedup.md")
        ch05_en = read("docs/en/part2/ch05_cleaning_dedup.md")
        ch48_zh = read("docs/zh/part13/ch48_t2i_t2v.md")
        ch48_en = read("docs/en/part13/ch48_t2i_t2v.md")

        self.assertIn("项目四：合成数学与代码数据工厂", zh_index)
        self.assertIn("项目四：合成数学与代码数据工厂", mkdocs)
        self.assertNotIn("项目四：合成数学与代码教材工厂", zh_index)
        self.assertNotIn("项目四：合成数学与代码教材工厂", mkdocs)
        self.assertIn("附录D：研究成果复现与工程交付指南", zh_index)
        self.assertIn("附录D：研究成果复现与工程交付指南", mkdocs)

        final_title = "Removing Noise, not Finding Gold: Quality Filtering for Large-Scale Pretraining"
        old_title = "The Data-Quality Illusion: Rethinking Classifier-Based Quality Filtering for LLM Pretraining"
        for content in (ch02_zh, ch02_en, ch05_zh, ch05_en):
            self.assertIn(final_title, content)
            self.assertNotIn(old_title, content)

        self.assertEqual(ch48_zh.count("Improving Image Generation with Better Captions"), 1)
        self.assertEqual(ch48_zh.count("HunyuanVideo: A Systematic Framework"), 1)
        self.assertEqual(ch48_zh.count("Open-Sora Plan: Open-Source Large Video Generation Model"), 1)
        self.assertEqual(ch48_zh.count("DALL·E 3 System Card"), 1)
        self.assertIn("Wan Team 2025", ch48_zh)
        self.assertIn("Wan Team 2025", ch48_en)
        self.assertNotIn("Wan et al. 2025", ch48_zh)
        self.assertNotIn("Wan et al. 2025", ch48_en)
        self.assertNotIn("Wan Team et al. 2025", ch48_zh)

    def test_batch8_removes_chatty_transition_markers(self) -> None:
        paths = [
            "docs/zh/part5/ch17_quality.md",
            "docs/zh/part6/ch20_agent.md",
            "docs/zh/part9/ch27_data_catalog_and_metadata_governance.md",
            "docs/zh/part9/ch29_data_valuation_and_reuse.md",
            "docs/zh/part13/ch44_pretrain_recipes.md",
        ]
        for path in paths:
            self.assertNotIn("值得注意的是", read(path), path)

    def test_chinese_chapter_titles_use_consistent_punctuation(self) -> None:
        mkdocs = read("mkdocs.yml")
        zh_index = read("docs/zh/index.md")
        for chapter in range(1, 49):
            path = next((ROOT / "docs" / "zh").glob(f"part*/ch{chapter:02d}_*.md"))
            h1 = path.read_text(encoding="utf-8").splitlines()[0]
            expected_prefix = f"# 第{chapter}章："
            self.assertTrue(h1.startswith(expected_prefix), f"{path} uses {h1}")
            self.assertIn(h1.removeprefix("# "), mkdocs)
            self.assertIn(h1.removeprefix("# "), zh_index)

    def test_project_14_front_matter_matches_the_bilingual_project_template(self) -> None:
        zh = read("docs/zh/part14/p14_video_generation.md")
        en = read("docs/en/part14/p14_video_generation.md")

        zh_markers = [
            "## 摘要",
            "## 关键词",
            "## 项目目标与交付物",
            "## 场景约束与数据边界",
            "## 1. 背景与目标",
            "## 2. 架构设计",
        ]
        en_markers = [
            "## Abstract",
            "## Keywords",
            "## Project Goals and Deliverables",
            "## Scenario Constraints and Data Boundaries",
            "## 1. Background and Objectives",
            "## 2. Architecture Design",
        ]
        self.assertEqual([zh.find(marker) for marker in zh_markers], sorted(zh.find(marker) for marker in zh_markers))
        self.assertEqual([en.find(marker) for marker in en_markers], sorted(en.find(marker) for marker in en_markers))
        self.assertNotIn("Reader Outcomes", en)
        self.assertEqual(en.count("## Keywords"), 1)
        self.assertNotIn("## 架构决策", zh)
        self.assertNotIn("## Architectural Decisions", en)
        self.assertIn("不覆盖完整的商业版权管理或大规模视频平台建设", zh)

        p11_en = read("docs/en/part14/p11_mini_deepseek.md")
        self.assertNotIn("Upon completing this chapter", p11_en)

    def test_final_audit_requires_references_only_for_chapters_and_projects(self) -> None:
        chapter = ROOT / "docs/zh/part1/ch01_data_change.md"
        project = ROOT / "docs/zh/part14/p01_mini_c4.md"
        appendix = ROOT / "docs/zh/appendix_g_datagallery_note.md"
        sourced_appendix = ROOT / "docs/zh/appendix_h_mindspore_note.md"

        self.assertTrue(final_publication_audit.requires_references(chapter))
        self.assertTrue(final_publication_audit.requires_references(project))
        self.assertFalse(final_publication_audit.requires_references(appendix))
        self.assertTrue(final_publication_audit.requires_references(sourced_appendix))

    def test_publish_lint_accepts_numbered_project_case_sections(self) -> None:
        report = publish_lint.lint_file(ROOT / "docs/zh/part14/p14_video_generation.md")
        structural_kinds = {kind for kind, _ in publish_lint.PROJECT_CASE_TERMS}
        findings = [issue.kind for issue in report.issues if issue.kind in structural_kinds]

        self.assertEqual(findings, [])


if __name__ == "__main__":
    unittest.main()
