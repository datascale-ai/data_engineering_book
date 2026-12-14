# 第9章 重标注与文档理解

<div class="chapter-authors">於俊；王柯；王聪</div>

## 摘要

网页配文可能只写了“办公桌”，没有提到桌上的物品及其相对位置。对于表格和票据，识别出文字后，还要知道每个数值对应哪一行、哪一列。本章介绍如何用视觉语言模型（VLM）补充描述、用边界框（BBox）标记对象，以及如何结合光学字符识别（OCR）和版面分析还原文档结构。通过对照原图抽检，可以区分描述遗漏、识别错误和坐标错位。

## 关键词

重标注；Re-captioning；OCR；文档理解；版面分析；BBox；Grounding；质量评估

## 本章内容

- 原始 Caption 的弱描述和漏描述对视觉语言模型能力的限制。
- 短描述、密集描述、Grounded Caption 与多模态对话的分层数据策略。
- 开源 VLM、商业 API、多模型互审和人工金标在重标注中的成本与风险。
- OCR、版面分析、表格解析和坐标对齐在文档理解中的作用。
- 重标注与 OCR 数据的机器质检、人工抽检和错误归因机制。

第8章介绍了如何筛除低分辨率图像、识别水印和敏感内容，并借助 CLIP Score (Radford et al. 2021) 筛查图文错配的样本。通过这些检查的图片，配文仍可能遗漏任务所需的信息。

例如，用户问“图中穿红衣服的女孩在做什么”，只回答“有一位穿红衣服的女孩”就漏掉了动作。若要根据财报扫描件回答“公司 2023 年第四季度营收同比增长了多少”，还要在表格中找到对应年份和季度的数值，才能进行计算。

前一个问题需要通过图像重标注（Re-captioning）补充动作和空间关系，后一个问题则要结合 OCR 和版面分析还原表格结构。

---

## 9.1 原始图像描述为何不足以支持训练

### 9.1.1 “弱描述”与“漏描述”带来的能力限制

网页图片的替代文本（alt text）服务于页面的具体用途。对浏览网页的人来说，简短说明可能已经足够。用于视觉问答或区域定位时，同一句话却可能漏掉任务所需的细节。

下面的例子参照 LAION-5B 等网页图文数据的常见形式构造 (Schuhmann et al. 2022)。设想一张照片中，阳光斜照在木质桌面上，桌上摆着机械键盘和一杯冰美式咖啡，背景是略显模糊的书架。网页配文却只有一句话。

> 一张办公桌

这段配文概括了场景，却没有交代键盘和咖啡杯的位置。若任务要求根据文字定位物体，还需标出对象及其所在区域。关于细粒度图文对齐，可参阅 GLIP (Li et al. 2022) 和 FIBER (Dou et al. 2022)。

还要区分描述遗漏和描述错误。若照片中有一只白猫，配文却只写“白色背景”，就要对照原图确认背景是否确为白色。模型在 MME (Fu et al. 2023) 或 MMBench (Liu et al. 2023b) 上的表现可以辅助评估整体能力，但仅凭总分无法判断某类配文造成了多大影响。

### 9.1.2 简略描述与长文本细节描述的分层差异

多模态训练的不同阶段通常需要不同粒度的视觉文本监督。研发与数据蒸馏管线可以按目标能力和训练阶段，将视觉数据划分为以下文本粒度：

1. **简短核心感知描述（Brief / Short-form Caption）**：
   - 展现形式：像“一只奔跑的金毛犬”或“两辆停泊的红色轿跑”。
   - 核心效用：此类数据成本较低且容易获得（十亿级别）。它的主要价值，是能够在**多模态预训练早期的对齐阶段（Stage 1: Modality Alignment）**迅速建立投影关系。
   - 工程作用：它类似于“看图识字卡片”，用于帮助 Transformer 底座将基础物体外形与名词词表（Vocabulary）建立初步对应。

2. **长文本密集结构化描述（Dense Detailed Caption / Recounting）**：
   - 展现形式：如“在一片光线充足的午后草地上，天空飘着两朵稀薄的积雨云。一只金毛犬正张着嘴向画面右侧奔跑...”
   - 核心效用：此类数据资源稀缺，原始互联网上抓取量较少，通常需要二次模型生成、人工合成或机器渲染。
   - 工程作用：它更适合在**高阶 SFT 微调阶段（Stage 2 & Stage 3: Visual Instruction Tuning & Preference Alignment）**注入，用于提升模型对复杂环境的细节观察和组织表达能力。

3. **混合配比（Data Mixing）的艺术**：
   - **不能只喂短描述**：预训练后期如果长期以短描述为主，模型可能缺少长句生成和复杂关系表达能力（Caption Degradation）。
   - **配比原则**：在 SFT 阶段，应同时保留短描述、密集描述和多模态对话三类样本，以兼顾概念认知、细节描述与指令服从性。具体比例需按模型能力目标和消融实验校准。

因此，要让模型从“看图识字（感知）”走向“图像理解、关系推理与指令回应（认知）”，需要将原生爬取的低信息文本与高质量重标注数据结合使用。核心工程路径就是 **Synthetic Re-captioning（大模型合成重述工程）**。

---

## 9.2 重描述策略 (Re-captioning) 的分层流水线

重描述（Re-captioning）的核心思想是：当原始网页标签过于简略或缺少细节时，使用能力更强的视觉语言模型或专家标注员，为图像生成更准确、更完整的描述文本。

对十亿量级的图片逐张重标注，需要大量推理资源。可先按原始配文的质量和任务需求分组，优先处理图像清晰、信息丰富但配文不足的样本，再根据预算分配模型和并发任务。

### 9.2.1 分层流水线：从轻量生成到多模型复核

为了兼顾 GPU 算力成本和标注可靠性，可以按样本难度和风险采用分层分诊策略：

#### （1）基础层：开源模型自动化批量重注（Fast Prompting）
对于构图简单、主体清晰的自然图像（如单纯风景照或单色背景下的商品图），如果规模很大，直接雇佣数据标注员或调用昂贵商业 API 并不经济。在这一基础层，数据工程团队通常依赖部署于内部私有算力集群的小参数开源视觉模型（如 LLaVA-1.5 (Liu et al. 2024)、Qwen2.5-VL (Bai et al. 2025)、InternVL3 (Zhu et al. 2025) 等）进行 **Fast Prompting（批量快速生成）**。

**严格的 Prompt 模板约束示例**：
为降低生成模型产生发散描述或无依据细节的风险，Prompt 需要明确约束事实性、长度和输出范围，并通过视觉核验或抽样复核验证结果。代码清单9-1给出一个重标注 Prompt 模板示例。

```text
[System Instruction]: You are an objective image-description annotator.
[Task]: Describe the main objects, actions, and physical background in this image concisely and accurately. 
[Constraint]: Do NOT use any generic filler words like 'This is an image of' or 'I can see'. Do NOT guess the location if no text is shown. Keep the entire response strictly under 50 words. Focus solely on visible facts.
```

*代码清单9-1：重标注 Prompt 模板示例*

该模板用于说明约束方式，生产环境应按模型版本、图像类型和安全策略进行 A/B 验证。

#### （2）中间层：多模型候选生成与视觉裁决
当面对复杂的交错场景、密集环境或含有细微文化特征的图片时，单一开源模型容易出现幻觉发散（例如把地上的黑色花园灌溉水管识别成黑色蛇）。
为了降低单一模型的系统性偏差，流水线可以把复杂样本升级到多模型候选生成与视觉裁决流程：
1. **并行生成（Parallel Inference）**：图像同时且独立地送入结构或训练数据不同的视觉引擎 $V_1$、$V_2$ 与 $V_3$，生成相互独立的候选描述。
2. **异构输出（Heterogeneous Output）**：三个视觉模型会同时生成三段不同描述 $C_1, C_2, C_3$。
3. **视觉裁决与融合（Vision-aware Judgement & Fusion）**：裁决模型必须同时接收原图和候选描述，逐项核验实体、属性和关系。候选间的一致性只能作为风险信号；单个模型发现的长尾实体不能仅因缺少多数票而删除，必要时应调用检测/OCR证据或进入人工复核。

#### （3）高价值层：人工精调与金标准标尺确立
在整个漏斗流水线的最高价值层，自动化脚本主要承担候选筛选与质检记录，数据科学小组会把样本交给经过培训的标注团队进行精标。这部分数据的比例取决于预算、任务风险和金标准评测集需求，不能直接套用固定占比。
这些人工标注不能只依赖低门槛众包。由于多模态对齐对名词精确度和层级结构有较高要求，标注员通常需要接受系统培训，并在专用内部标注工具上逐一确认细小区域。虽然这部分数据占比很低，但它构成了后续重描述打分系统（Reward Model）或微调底层基座模型（Base Model）时的重要**人工金标准样本（ground truth）**。

表9-1比较四类重标注生产方式的成本驱动、吞吐约束、能力和风险。

*表9-1：重描述自动化生产梯队*

| 重述层级调度方式 | 成本驱动因素 | 吞吐约束 | 复杂场景及图表解析能力 | 主要优势与落地风险 |
| :--- | :--- | :--- | :--- | :--- |
| **小参数 VLM 本地批刷** | GPU 卡时、模型量化方式、图片分辨率 | 受本地推理并发和 I/O 影响 | 弱（面对表格通常表现不足） | **优势**：成本低，能快速建立基础物体对齐。<br>**风险**：容易产生幻觉，不适合细粒度训练。 |
| **头部商业 API 提纯** | API 单价、输入图片尺寸、输出长度、重试率 | 受服务商并发限流和安全策略影响 | 强 | **优势**：语境常识较强，产出的长文本密度较高。<br>**风险**：预算消耗快，且可能受安全策略影响出现拒答。 |
| **私有化混合框架多路互审** | 多模型卡时、调度等待、裁决模型成本 | 受最慢模型和串行裁决影响 | 中等 | **优势**：可本地运行，降低数据泄露风险，并通过交集降低幻觉。<br>**风险**：架构复杂，多节点串行等待会拖慢节奏。 |
| **多轮人工精标** | 专家工时、培训成本、质检比例、返修率 | 受专家供给和视觉疲劳影响 | 强 | **优势**：可作为高质量标尺数据。<br>**风险**：难以规模化，标注员可能因视觉疲劳导致拖拽错位。 |

注：表9-1不列固定成本和吞吐数字。实际结果取决于模型版本、云厂商/API 定价、并发限制、图片分辨率、缓存策略和人工标注地区；生产项目应通过小批量压测估算单位样本成本。

### 9.2.2 从粗粒度图像描述到细粒度空间对齐：BBox 注入

传统 Image Caption 技术的主要瓶颈在于：它往往只把图像映射为一组词汇或一句描述。只堆叠文字标签，仍然不足以训练具备空间定位、数学几何感和物理方位感的视觉助理模型。为此，数据工程上需要引入**细粒度属性定位标记（Fine-grained Grounding）**。

在这个模块中，原本给人类阅读的连续文本，需要被转化为一套自带坐标信息的数据流标记结构。在高分图片的重写流水线上，架构师会在旁路（Side-car Workflow）调用 **GroundingDINO** (Liu et al. 2023c)、**SAM (Segment Anything Model)** (Kirillov et al. 2023) 等零样本或弱监督目标检测框架，提取图像中物体的精确像素或归一化坐标序列（例如：画面深处的一颗苹果定位于 `[x_min=320, y_min=550, x_max=450, y_max=690]` 的包围盒中）。

面对这种底层结构，下游负责整合的文本组装脚本不再只输出“一个通红的苹果放置在靠左下侧的方桌上”这样的自然语言句子，而是会向训练文本中**注入结构化且闭合的 XML 定位标记**。代码清单9-2展示了一个 XML Grounding 示例。

```xml
在画面深处的木制方桌左下位置，放置着一颗 <object name="apple" bbox="[[320, 550, 450, 690]]">苹果</object>；其左侧还有一摞 <object name="book" bbox="[[500, 520, 680, 750]]">医学书籍</object>。
```

*代码清单9-2：XML Grounding 定位标记示例*

坐标与对象为说明性样例，生产环境应由检测模型输出、人工抽检和坐标归一化规则共同约束。

这样做的原因是 Transformer 本身并不天然具备“远近、左右、高低”的绝对空间感知。当大量从自然语言词汇扩展到 `[Bbox_xx_yy]` 离散坐标令牌的数据组合进入 SFT 流水线后，模型不仅可以回答“图里有什么”，还可以在“指出苹果在哪里”这类任务中输出坐标或区域引用。这是降低空间幻觉、支撑网页视觉代理（Web Visual Automation Agent）等应用的基础数据设计。

*规模化重描述 JSONL 样例（Re-captioning Schema）。以下字段和路径均为脱敏示例。*
最终经过 VLM 合成的重描述数据，会被封装成带有严格元数据的 JSONL 文件。代码清单9-3给出一个示意样例，字段和路径均为脱敏示例。

```json
{
  "image_id": "laion_5b_recap_001923",
  "image_path": "s3://dataset/images/001923.jpg",
  "image_width": 1920,
  "image_height": 1080,
  "original_caption": "IMG_2023_Office.jpg",
  "recaption": {
    "dense_caption": "在画面深处的木制方桌的左下位置，静静放置着一颗红润透亮的苹果...",
    "source_model": "example-vlm-version",
    "generation_prompt": "You are an objective image-description annotator..."
  },
  "bbox_format": "xyxy",
  "coordinate_space": "pixel_top_left_half_open",
  "grounding_bboxes": [
    {"entity": "apple", "bbox": [320, 550, 450, 690]}
  ],
  "clip_score": 0.82,
  "quality_flag": "PASS"
}
```

*代码清单9-3：重描述 JSON 记录脱敏示例*

**字段解释**：

- `original_caption`：原始爬取的低信息标签。
- `recaption`：大模型合成的长文本描述与生成模型源记录。
- `grounding_bboxes`：记录检测模型提取的对象边界框。解读坐标时，需同时确认图片尺寸、坐标格式和边界约定。
- `clip_score` 与 `quality_flag`：分别记录图文匹配分数和质量判定结果。将样本标为 `REJECT` 前，应按编码器版本、语种和图片类型抽检，校准判定阈值。图9-1展示了图像描述与 OCR 结果如何汇入同一条记录。

![图9-1：图像重标注与 OCR 并行处理流程](../../images/part3/Yu-Chap09-Fig01.svg)

*图9-1：图像重标注与 OCR 并行处理流程*

至此，针对自然图像与纯景物类图片的重标注管线已经建立。真正影响企业级视觉模型落地能力的，是下一类高密度字符场景：长文档阅读推理与复杂商业报表的结构化解析。

---

## 9.3 OCR 增强与长文档理解

在自然景物图片中，普通基座 VLM 可以较好地区分常见物体类别。但面对扫描版增值税发票、包含多级标题和嵌套合并单元格的 PDF 商业研报残页时，即使将图像切分推高至 AnyRes 或 4K 分辨率，模型仍可能读错关键小数点，或把不同列的财报数据错误关联，最终产生幻觉。

这背后的困难主要来自字符尺度、视觉 Token 预算、训练语料覆盖和版面结构。文本是稀疏、离散的符号系统，差一个偏旁、符号或小数点就可能改变语义；当字符在缩放或分块后只占少量像素时，端到端视觉模型容易失去细节。自注意力并不等同于卷积降采样，OCR-free 文档模型也可以端到端学习文字与版面，但其效果仍取决于分辨率、训练覆盖和任务复杂度。

因此，外部 OCR 与文档解析是一条可审计的工程路线，而不是所有模型的必经结构。它可以与 OCR-free 路线并行评估，并通过字符准确率、版面结构和下游问答指标选择。

### 9.3.1 文档图像的结构化解析工序 (Layout Parsing)

处理长文档并不是简单调用 OCR 或云视觉 API 后拉回连续文本。商业长文本存在常见且难处理的**非线性视觉排版（Non-linear Layouts）**：左右分栏的双栏学术论文、横插在段落中间的财报宽图、侧边竖排的审阅注释，以及页眉页脚和防伪水印干扰。如果在进入模型之前不预先进行基于视觉结构感知的“解构重组”，直接提取出的文字序列往往缺少逻辑顺序。

在成熟的数据清洗车间中，文档预处理通常被拆分为层级化流水线：

1. **第一级：版面边界定位（Layout Detection）**
   第一层通常是基于目标检测架构训练的文档版面检测器，用于定位标题、正文、脚注、图表容器和代码块。LayoutLMv3 (Huang et al. 2022) 更适合在已有 OCR token、边界框和图像信息上进行布局感知的文档理解，不应与页面区域检测器视为同类组件。
2. **第二级 OCR：多维领域特化提取管线（Domain-specific Extraction Pipeline）**
   完整 PDF 被切分为独立像素模块（Cropped Patches）后，会被并发推送（Dispatch）给领域特化的提取管线：
   - **文档级文本提取**：对于纯文字段落，分发给 Tesseract 或 PaddleOCR 完成文字检测与识别；拼写和术语纠错属于后处理步骤，必须保留原始识别结果和置信度。
   - **数学公式与学术页面解析**：密集公式组应路由给公式识别模型，并用语法解析和渲染回比验证 LaTeX。Nougat (Blecher et al. 2023) 面向整页学术文档到标记文本的解析，可作为页面级路线，但不能保证每个公式都还原为严格 LaTeX。
   - **复杂表格拓扑重构**：带有合并单元格与跨页表头的表格最难处理。可以使用类似 TableMaster 的专门架构，将视觉上的横竖线转换为机器可读的 HTML 表格标签链或 Markdown 树。

图9-2展示了从文档版面到模型输入序列的转换过程。每段识别出的文字都要能追溯到原图中的位置。例如，可在文本后追加 `<box_coord>` 坐标串，并按阅读顺序排列各个文本块。这样，即使表格中多次出现同一数字，也能根据位置区分它们所属的行和列。

![图9-2：文档版面到输入序列的映射](../../images/part3/Yu-Chap09-Fig02.svg)

*图9-2：文档版面到输入序列的映射*

### 9.3.2 文本引擎对超高分辨率输入的降维作用

这种建立在“视觉特征提取 -> Bounding Box -> 结构化离散字符串序列”基础上的数据预处理机制，可以显著降低底层训练集群的字符识别负担。原本需要视觉模型在训练期识别的高难度字符集，已经在预处理阶段（CPU/GPU 混合 OCR Pipeline）中被解析为长文本 Prompt，并作为上下文输入。此时，视觉模型只需在相对较低的分辨率下处理全图，**提取宏观的排版布局与物理空间特征即可**。

系统随后将部分高难度字符识别负荷转移到文本侧，将长文本账单分析任务（如第三行和第十行的乘积是多少）交给计算成本相对可控的**长上下文序列分析器（Long-context LLM）**。
这会将多模图文理解中的一部分二维视觉解析问题，转化为长上下文阅读（Long-context Comprehension）问题。也正因如此，Qwen-VL (Bai et al. 2023) 等架构能够通过 OCR、版面结构和视觉特征结合，在复杂财报、商业文档和试卷类任务中取得较好表现。

---

## 9.4 质量评价框架、抽检漏斗与缺陷归因测试矩阵

在 OCR 与长程 Re-captioning 联合管线中，如果质量监督缺位，少量解析失败样本或幻觉标签也可能在长周期训练中被放大。实际容忍度取决于训练阶段、数据权重和目标任务。因此，合成后的重标注数据进入主训练流之前，需要经过规模化质量检查和抽样复核。

### 9.4.1 机器评分与启发式验证（Heuristic & Model Scaling Validation）

对于数亿级别的数据，人工无法覆盖足够比例的样本。首先需要部署全量自动化的大规模启发式与验证模型（Heuristic & Scaled Validator）：

1. **描述—图像一致性交叉校验（Consistency Validation）**：
   - **实体与关系抽取**：使用与目标语种匹配的分词、实体和关系抽取模型，从密集描述中得到主体、属性、动作和关系；模型和词表版本必须记录。
   - **一致性标准**：在统一的文本模板和同一视觉—文本编码器下，分别评估完整描述分数、实体覆盖率、属性一致性和关系一致性。单个实体分数的均值不能直接与完整原始 Caption 比较。阈值应由人工标注验证集校准，异常批次先隔离抽检，而不是仅凭一次分数下降判定生成失败。

2. **标点、正则与重复环路过滤（Syntax & Glitch Sweeping）**：
   - 即便不运行复杂的几何语义模型，只检查生成文本的字符排布也能发现严重合成质量问题。例如，OCR 与版面解析输出中可能出现孤立的未闭合 HTML 标签 `</html>`、连续的 `[ERROR] [NO_RESPONSE]`、乱码（如 `äääää`）或占位符污染。
   - 另一类高风险问题是大模型长程推理陷入重复环路，例如连续多行完全重复。若系统日志中此类正则异常截断率超过节点水位线，调度节点应暂停该推理实例并隔离输出数据。水位线需要根据历史批次分布设定。

### 9.4.2 Human-in-the-Loop 人工盲抽与多层归因框架

即便机器质检指标全部通过，最后一道**专家人工盲抽校验池（Human-in-the-Loop Blind Sampling & Verification）**仍然必要。每天，总控中心可随机抽样调取包含复杂嵌套结构的文档测试用例样本，派发给专业人工审核团队。20,000 张/日这类数字仅为大型团队的示例口径，实际抽样量应按数据量、风险等级和预算确定。

这批专家不仅要评判优劣，还要从长文档 Token 列表中为模型开发团队提供错误归因报告。为了减少训练发散后的责任不清（例如视觉工程师认为语言底座不足，语言工程师认为视觉特征缺失），评测组需要建立事故定性分流排查树：

表9-2按错误类型列出排查和修复方法。若文字本身正确，但读出的数值属于相邻列，应优先检查版面和坐标映射。

*表9-2：OCR 错误归因与修复矩阵*

| 错误特征在模型输出中的表现 | 专家工作台根源鉴定 | 核心修复策略与架构迭代方案 |
| :--- | :--- | :--- |
| **细小数学公式或表格小数点读错** | 外挂 OCR 或 Table 识别引擎提取精度不足。 | 更换或微调上游 Paddle/Mathpix/Table OCR 模型；补充密集表格样本；必要时提高文档入模分辨率。 |
| **版面结构错乱：标题串区，图例进入第二栏正文** | PDF 版面检测或阅读顺序恢复失效，或受到水印/栏线干扰。 | 重做布局节点聚合与阅读顺序规则；从弱规则抽取升级为文档版面检测器，并用布局感知模型做下游理解。 |
| **细节幻觉：把笔筒解释为不存在的物体或抽象含义** | Re-captioning 模型在合成长文本时过度发散，产生常识或视觉实体幻觉。 | 换用更严格的重标注模型；引入看图裁决与实体一致性过滤；降低无证据修饰词权重。 |
| **答非所问或输出异常乱码** | 可能是多线程数据序列化、Byte-Pair 打包或 Tokenizer 词表映射转换出错。 | 回到数据读取算子层排查；检查 Placeholder、特殊 Token、编码和 batch 拼装逻辑。 |

---

## 9.5 匿名化复合案例与章节衔接

### 9.5.1 金融行研知识库的 OCR 重构（匿名化复合案例）

以下案例综合了多种文档处理问题，已做匿名化处理。某金融团队计划从行业研报和脱敏财务报表中提取信息，辅助分析人员核对数据。起初，团队将 PDF 和扫描件按页拆分，直接把页面图像交给视觉模型问答。

首轮盲测中，模型能辨认出页面上的表格，却经常把相邻行的营收数字混在一起。例如，询问某项业务的同比变化时，模型有时会引用另一项业务的数据。遇到带页眉水印的长篇招股书，定位原始数字也更加困难。

团队暂停训练，用约半个月时间重新处理这批财报。新流程先按版面分区，分别提取饼图、折线图和表格，再用表格 OCR 识别单元格内容，记录边界框与行列关系。表格以 HTML 或 Markdown 保存，并关联页码、图表编号和来源信息。

团队修正 OCR 结果和版面结构后，重新开展小规模训练，分环节评估效果。先统计字符准确率和字段准确率，结合人工抽检评估文字识别效果，再用版面和表格结构指标检查解析结果。随后用 ChartQA (Masry et al. 2022) 评估图表问答能力，用 TabMWP (Lu et al. 2022) 评估半结构化表格中的数学推理能力，最后用人工编制的财报问答集做端到端验收。

这些指标分别反映不同环节的表现。例如，字符准确率提高，并不意味着模型能把数值归入正确的年份。比较修订前后的结果时，应保持模型规模、训练预算和评测集一致，避免将单个项目的收益直接推广到其他场景。

### 9.5.2 从静态文档走向长时序数据

在一张发票上，坐标能帮助模型把金额与项目名称对应起来。换成一段讲解发票的视频，同一个金额可能先后出现在多个画面中，还会被讲解者读出。

此时，仅记录文字在画面中的位置还不够。需要进一步标明它在哪些帧中可见，哪一段语音提到了它，以及字幕是否与语音同步。

第10章将介绍如何通过视频切片、语音转写和时间校准建立这些联系。

## 本章小结

重标注应补充任务所需、且能从原图核实的信息。简短描述可以概括场景，密集描述和多轮问答可以补充动作与关系，边界框则标明描述指向的区域。抽检时，应分别记录遗漏的细节和缺乏画面依据的推断。

文档理解还要求保留文字、表格和公式之间的空间关系。以财报为例，即使数值识别正确，把它归入错误的年份仍会导致问答出错。复核时，可从答案回查单元格、表头和原页，再判断错误出在文字识别、版面解析、坐标映射还是序列化环节。

自动检查可以发现重复描述和格式错误。描述是否符合画面、表格是否保留原有行列关系，还需对照原图抽检。修订后，用同一批样本复测，才能判断改动是否解决了原来的问题。

## 参考文献

Bai J, Bai S, Yang S, Wang S, Tan S, Wang P, Lin J, Zhou C, Zhou J (2023) Qwen-VL: A Versatile Vision-Language Model. arXiv preprint arXiv:2308.12966.

Bai S, Chen K, Liu X, Wang J, Ge W, Song S, Dang K, Wang P, Wang S, Tang J, Zhong H, Zhu Y, Yang M, Li Z, Wan J, Wang P, Ding W, Fu Z, Xu Y, Ye J, Zhang X, Xie T, Cheng Z, Zhang H, Yang Z, Xu H, Lin J (2025) Qwen2.5-VL Technical Report. arXiv preprint arXiv:2502.13923.

Blecher L, Cucurull G, Scialom T, Stojnic R (2023) Nougat: Neural Optical Understanding for Academic Documents. arXiv preprint arXiv:2308.13418.

Fu C, Chen P, Shen Y, Qin Y, Zhang M, Lin X, Qiu Z, Lin W, Yang J, Zheng X, Li K, Sun X, Wu E (2023) MME: A Comprehensive Evaluation Benchmark for Multimodal Large Language Models. arXiv preprint arXiv:2306.13394.

Dou Z Y, Xu Y, Gan Z, Wang J, Wang S, Wang L, Zhu C, Zhang P, Yuan L, Peng N, Liu Z (2022) Coarse-to-Fine Vision-Language Pre-training with Fusion in the Backbone (FIBER). Advances in Neural Information Processing Systems 35:32942-32956. https://doi.org/10.52202/068431-2387.

Huang Y, Lv T, Cui L, Lu Y, Wei F (2022) LayoutLMv3: Pre-training for Document AI with Unified Text and Image Masking. In: Proceedings of the 30th ACM International Conference on Multimedia, pp 4083-4091. https://doi.org/10.1145/3503161.3548112.

Kim G, Moon S, Xu R, Yim J, Park J, Seo J, Baek J, Yoo M, Park S, Park S (2022) OCR-Free Document Understanding Transformer (Donut). In: European Conference on Computer Vision, pp 498-517.

Kirillov A, Mintun E, Ravi N, Mao H, Rolland C, Gustafson L, Xiao T, Whitehead S, Berg A C, Lo W, Dollár P, Girshick R (2023) Segment Anything (SAM). In: Proceedings of the IEEE/CVF International Conference on Computer Vision, pp 4015-4026.

Lee J, Jia M, Sangkloy P, Krishnamurthy J, Han S, Chang S F, Hutchinson B (2023) Pix2Struct: Screenshot Parsing as Pretraining for Visual Language Understanding. In: Proceedings of the 40th International Conference on Machine Learning, pp 18893-18912.

Li L H, Zhang P, Zhang H, Yang J, Li C, Zhong Y, Wang L, Yuan L, Zhang L, Hwang J N, Chang K W, Gao J (2022) Grounded Language-Image Pre-training (GLIP). In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp 10965-10975. https://doi.org/10.1109/cvpr52688.2022.01069.

Liu H, Li C, Wu Q, Lee Y J (2023b) MMBench: Is Your Multi-modal Model an All-around Player? arXiv preprint arXiv:2307.06281.

Liu S, Zeng Z, Ren T, Li F, Zhang H, Yang J, Li C, Yang J, Su H, Zhu J, Zhang L (2023c) Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection. arXiv preprint arXiv:2303.05499.

Liu H, Li C, Li Y, Lee Y J (2024) Improved Baselines with Visual Instruction Tuning (LLaVA-1.5). In: CVPR 2024, pp 26296-26306. https://doi.org/10.1109/cvpr52733.2024.02484.

Lu P, Qiu L, Chang K W, Zhu W, Rajpurohit T, Clark P, Kalyan A (2022) Dynamic Prompt Learning via Policy Gradient for Semi-structured Mathematical Reasoning (TabMWP). arXiv preprint arXiv:2209.14610.

Masry A, Long D, Tan J Q, Joty S, Hoque E (2022) ChartQA: A Benchmark for Question Answering about Charts with Visual and Logical Reasoning. In: Findings of the Association for Computational Linguistics: ACL 2022, pp 2263-2279. https://doi.org/10.18653/v1/2022.findings-acl.177.

Radford A, Kim J W, Hallacy C, Ramesh A, Goh G, Agarwal S, Sastry G, Askell A, Mishkin P, Clark J, Krueger G, Sutskever I (2021) Learning Transferable Visual Models From Natural Language Supervision (CLIP). In: ICML 2021, pp 8748-8763.

Schuhmann C, Beaumont R, Vencu R, Gordon C, Wightman R, Cherti M, Coombes T, Katta A, Mullis C, Wortsman M, Schramowski P, Kundurthy S, Crowson K, Schmidt L, Kaczmarczyk R, Jitsev J (2022) LAION-5B: An Open Large-Scale Dataset for Training Next Generation Image-Text Models. Advances in Neural Information Processing Systems 35:25278-25294.

Zhu J, Wang W, Chen Z, Liu Z, Ye S, Gu L, Duan Y, Tian H, Su W, Shao J, Gao Z, Cui E, Cao Y, Liu Y, Xu W, Li H, Wang J, Lv H, Chen D, Li S, He Y, Jiang T, Luo J, Wang Y, He C, Shi B, Zhang X, Shao W, He J, Xiong Y, Qu W, Sun P, Jiao P, Wu L, Zhang K, Deng H, Ge J, Chen K, Wang L, Dou M, Lu L, Zhu X, Lu T, Lin D, Qiao Y, Dai J, Wang W (2025) InternVL3: Exploring Advanced Training and Test-Time Recipes for Open-Source Multimodal Models. arXiv preprint arXiv:2504.10479.
