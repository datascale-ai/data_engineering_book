# 第十二篇：专项数据集与多模态数据工程实践

## 本篇定位

第十二篇承担全书的方法验证功能。前十一篇已经建立数据生命周期、文本预训练、多模态处理、对齐数据、推理数据、检索增强生成（Retrieval-Augmented Generation，RAG）、数据运维（Data Operations，DataOps）、数据资产化、Agent 自动化和合规治理等框架；本篇将这些方法落实到具体数据对象中，并按照“文本语料、图文候选池、视觉文档与表格、视觉推理、语音音频、推理轨迹”的顺序，检验专项数据集如何被定义、构建、评测、发布和复现。

本篇不以罗列数据集名称为目标，而以“不同模态和数据形态下，专项数据集与业界数据工程数据集如何形成可复查资产”为主线。第38章和第39章先从开放 Web 文本语料与图文候选池切入，呼应第二篇的文本预训练数据工程和第三篇的图文多模态数据工程；第40章和第41章进入视觉文档、表格、图表、医学图像和工具调用轨迹；第42章将语音与音频交互数据单独展开；第43章以推理轨迹压缩收束，连接第六篇推理数据、第十三篇推理模型与强化学习（Reinforcement Learning，RL）数据工程，以及第十四篇项目实战。

向前看，本篇承接第二篇的文本语料、第三篇的多模态数据、第五篇的合成数据、第六篇的工具与推理数据、第八篇的数据运营和第十一篇的合规治理。向后看，本篇为第十三篇的开源模型数据配方和第十四篇的项目案例研究提供可引用的工程证据。

## 术语口径

本篇统一使用“专项数据集”描述围绕特定任务、场景或评测协议构建的数据资产；使用“样本 schema”描述字段、输入、输出、监督信号和质量标签的结构约定；使用“评测协议”描述指标、切分、基线、错误归因和复现条件。每个案例均明确数据集解决的工程问题，而不局限于介绍名称、规模或模型任务。

## 本篇目录

- [第38章：文本语料工程：Web 与溯源账本](ch38_text_corpora_transparent_ledger.md)
- [第39章：图文工程：过滤与 DataComp](ch39_image_text_candidate_pool_data_engineering.md)
- [第40章：文档表格工程：稀疏表格](ch40_visual_document_table_data_engineering.md)
- [第41章：视觉推理工程：图表与工具](ch41_visual_reasoning_tool_data_engineering.md)
- [第42章：语音数据工程：控制与安全](ch42_speech_audio_interaction_data_engineering.md)
- [第43章：推理轨迹工程：压缩与掩码](ch43_reasoning_trace_compression_data_engineering.md)

## 内容组织

第38章结合 FineWeb 与 Dolma 两个互补案例，围绕开放 Web 文本抽取、过滤去重、隐私处理、来源账本和可归因评估展开，并与第二篇文本预训练数据工程和第十三篇预训练配方形成方法衔接。

第39章以 LAION-5B 为主线案例并以 DataComp 作为评测协议参照，讨论图文候选池、多模态筛选通道、质量评估和治理边界，承接第38章的开放 Web 来源讨论，并衔接第三篇的图文多模态数据工程。

第40章结合 StructBill-CN 与 SparseTable-Bench 两个专项案例，围绕视觉文档、票据字段、表格结构和空单元格鲁棒性展开，并连接第三篇的光学字符识别（Optical Character Recognition，OCR）、文档理解与跨模态对齐方法。

第41章结合多图表信息图与 MedImage-ToolVQA 两个专项案例，围绕视觉证据、跨图表推理、医学图像感兴趣区域（Region of Interest，ROI）和工具调用轨迹展开，衔接第六篇的 Agent 数据、第十篇的数据工程 Agent（Data Engineering Agent）和第十一篇的隐私合规。

第42章单独讨论 VoiceStyleControl，围绕语音交互、语音到语音（Speech-to-Speech，S2S）、文本转语音（Text-to-Speech，TTS）、风格标签、授权状态和滥用风险治理展开，呼应第三篇的视频与音频数据工程。

第43章单独讨论 Latent-Switch-69K，围绕长思维链（Long Chain-of-Thought，Long-CoT）压缩、隐式计算预算（latent budget）、学生序列（student sequence）和监督掩码（supervision mask）展开，向后衔接第十三篇的后训练、推理模型、RL 数据工程和第十四篇的 R1 推理数据飞轮项目案例。

## 配套附录

专项数据集的工具选型、发布核查、成本估算和复现证据，分别可参阅[附录A](../appendix_a_tools_and_frameworks_quick_reference.md)、[附录B](../appendix_b_compliance_and_release_checklist.md)、[附录C](../appendix_c_cost_estimation_and_resource_templates.md)和[附录D](../appendix_d_paper_to_implementation_guide.md)；解析与评测异常可查[附录E](../appendix_e_common_bug_debugging_manual.md)。第41章使用 MindSpore 的实践链路另见[附录H：MindSpore 技术附录与致谢](../appendix_h_mindspore_note.md)。
