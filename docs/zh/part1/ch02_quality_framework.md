# 第2章：LLM 数据生命周期与质量评估框架

<div class="chapter-authors">於俊；陈长汶；王柯</div>

## 摘要

本章建立贯穿全书的数据质量评估框架。大模型项目中的“高质量数据”并不是单一指标，而是随训练阶段、任务目标和业务场景动态变化的多维约束。章节首先说明算法、数据、标注和产品团队为何会在质量定义上产生分歧，并提出以数据质量术语契约统一沟通。随后，本章按照预训练、指令微调、偏好对齐和检索增强生成（Retrieval-Augmented Generation，RAG）应用四个阶段，拆解质量目标、检测指标和典型风险；再从样本级、批次级、数据集级和系统平台级建立分层评估视角。最后，本章给出六类核心数据缺陷、数据发布评分卡、持续集成/持续部署（Continuous Integration/Continuous Deployment，CI/CD）质量闸门和匿名化复合案例，说明如何把质量评估转化为可执行的治理动作、告警策略和回滚机制。

## 关键词

数据质量评估；数据生命周期；数据评分卡；基准污染；数据治理；RAG 评估；DataOps

## 本章内容

- 跨团队数据质量术语与指标语言的统一方法。
- 不同训练阶段的数据质量目标和评估方法。
- 常见数据缺陷与检测、阻断及复盘指标之间的映射关系。
- 数据发布评分卡、质量闸门和回滚流程的设计原则。

## 2.1 为什么需要统一质量语言

在大模型开发过程中，不同专业背景的团队往往在“什么是好数据”上存在显著认知差异。这种缺少统一“质量语言”的情况，是造成许多 LLM 项目延期、返工或模型效果不稳定的重要原因。

### 2.1.1 团队对"高质量数据"的误解来源

在一个典型的大模型研发团队里，"高质量数据"对不同角色意味着截然不同的东西。以下三个匿名化复合场景综合了一线项目中常见的联合评审会分歧，用来说明这种认知断层的风险。

**场景一：算法研究员 vs 数据工程师**

> **算法研究员**（看着 Loss 曲线）："你们的新批次数据有问题，训练步骤 8000 之后 Loss 不再下降并出现回升，冻结代码评测集上的生成能力也下降了。"
> **数据工程师**（指着质量报告）："不对！这批数据的清洁度评分是 0.91，比上一版高了 5 分，我们专门加了更严格的长度过滤，质量是最好的一版。"

问题根因：两人说的"质量"根本不是同一个维度。严格的长度过滤把那些包含边界情况的长代码片段全部过滤掉了——提升了"噪声维度"的质量，却降低了"覆盖度维度"的质量。

**场景二：标注专家 vs 数据工程师**

> **标注专家**："你们给我这批 SFT 原始数据太差了，里面一半答案在事实上是错的，有的把 2023 年的事件说在 2021 年。"
> **数据工程师**："这批数据我专门用 KenLM 跑过困惑度过滤，PPL 分布较好，语言流畅度很高啊。"

问题根因：PPL 衡量文本相对于参考语言模型分布的可预测程度，不能直接表示事实准确性。语言流畅但事实错误的段落仍可能取得较低的 PPL；因此，PPL 过滤无法覆盖标注专家所关注的事实核验维度。

**场景三：产品经理 vs 算法研究员**

> **产品经理**："模型在线上对用户的金融问题频繁幻觉，昨天一个用户问某股票今年的分红，模型一本正经地给出了去年的错误数据。"
> **算法研究员**："在我们的基准评测集上，这个模型的金融知识问答准确率超过上一版本。"

问题根因：内部评测集的金融知识截止时间是上一年，而用户在线上问的是实时信息，**时效性（Staleness）**这个质量维度在内部评测中根本没被设计进去。

三个场景的共同点是：每一方都基于自身职责理解“质量”，但这些局部定义没有形成共同指标体系，最终造成模型表现的系统性偏差。

**落地方案：建立数据质量术语与指标契约**

项目启动阶段可以通过跨团队评审形成《数据质量术语与指标契约》（关于数据选择方法论的系统综述见 Albalak et al. 2024; Longpre et al. 2023; Nait Saada et al. 2025）。契约首先需要为项目中的“质量”定义完整的维度清单，例如准确性、多样性、重复率、时效性和安全性，并为每个维度规定可计算的对象、口径与阈值来源，避免停留在定性描述层面。

其次，契约应为不同训练阶段分别定义合格阈值。预训练数据与监督微调（Supervised Fine-Tuning，SFT）数据在规模、目标和风险维度上存在显著差异，阈值不能直接混用。契约还应建立术语到实现的精确映射：例如，“重复率过高”需要落实为“使用指定 MinHash 配置计算后，Jaccard 相似度超过项目阈值的样本对比例”，并同时记录分词、分片和候选召回配置，使团队对指标含义和计算结果形成一致解释。

这份契约不是静态文件，而是随项目进展持续演进的版本化文档。在模型版本发布、数据配方调整或业务风险发生变化等重要里程碑后，应复核已有指标定义是否仍然适用，并记录扩展、调整及兼容性影响。

### 2.1.2 生命周期视角下质量目标为何会动态变迁

数据质量不是静态标准。随着数据生命周期推进，不同阶段的核心目标和风险会发生变化；若以同一组固定阈值衡量全部阶段，容易造成误判。

表2-1汇总了相应的对比和工程要点。

*表2-1：四阶段质量目标演变矩阵。来源：本书整理。*

| 训练阶段 | 典型数据规模 | 最核心的质量诉求 | 主要检测指标 | 典型缺陷与风险 | 主要处理工具 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **预训练 (Pre-training)** | 数百 B ~ 数十 T Tokens | 高多样性、低重复率、广泛知识覆盖 | N-gram 重复率、PPL 分布、领域比例、语言分布 | 文本去重不彻底（"复读机"）；基准题库混入（评测分数虚高）；垃圾 SEO 占比过高 | MinHash / SimHash；fastText 语言识别；KenLM；Quality Classifier |
| **指令微调 (SFT)** | 数万 ~ 数百万条指令对 | 指令多样性、格式合规性、逻辑链条完整 | 指令困难度分布、格式合规率、事实准确率 | 指令语义近似重复；答案格式混乱；答案事实错误 | 向量或 shingle 候选去重并人工复核；带证据的模型辅助核验；Schema 校验 |
| **偏好对齐（基于人类反馈的强化学习，Reinforcement Learning from Human Feedback，RLHF；直接偏好优化，Direct Preference Optimization，DPO）** | 数万 ~ 数十万条偏好对 | 偏好差异显著性、价值观贴合度、无害性 | 标注一致性 Cohen's κ (Cohen 1960)；chosen/rejected 质量差距；毒性评分 | 一致性低于项目按标签分布和风险校准的阈值；对比信号弱；存在文化偏见 | 多轮 calibration；奖励模型（Reward Model，RM）预筛；Perspective API (Lees et al. 2022) |
| **RAG 应用落地** | 数千 ~ 数万篇文档 | 时效性、业务覆盖率、检索召回精度 | 知识截止时间分布；场景覆盖召回率；Faithfulness 评分 | 知识库超过业务更新周期；切片粒度不当；PDF 解析乱码 | LlamaIndex / LangChain；Ragas 评估框架；Embedding 质量评估 |

从表格中可以看到：同样是"质量评估"，从预训练阶段的"去重率与 PPL 分布"到 RLHF 阶段的"标注一致性与偏好差距"，主要指标已经发生切换。一个在预训练阶段合格的数据集，放到 SFT 阶段可能因为事实精度、格式合规或任务覆盖不足而不合格。这种阶段性的质量目标迁移，要求数据工程团队建立**分阶段的质量合同（Phase-Specific Quality Contract）**，而不是使用单一通用标准衡量所有阶段。


### 2.1.3 没有统一框架时的治理失效现象
当缺乏统一的数据质量评估框架时，项目容易出现治理失效。典型症状包括：

1. **指标孤岛（Metric Silos）**：预训练团队用 PPL 为核心脚本；微调团队用基于最长公共子序列的文本相似度指标（Recall-Oriented Understudy for Gisting Evaluation - Longest Common Subsequence，ROUGE-L）衡量回复质量；安全团队用 Perspective API 的毒性分数作为合规指标。三套系统之间缺少公共语言。当某批数据同时触发多个团队的告警时，团队很难判断由谁主导修复，也难以确定哪个指标具有发布否决权。

2. **噪声传导放大（Noise Propagation Amplification）**：没有统一框架时，上游数据管线的小噪声往往无法被早期拦截，沿着管线扩散放大，在下游形成更高的排查与修复代价：

代码清单2-1给出了噪声传导放大的流程示例。

```text
【爬取/存储层】  少量 base64 编码图片混入文本流
      ↓  未被及时拦截（无统一缺陷标准）
【清洗/训练层】  这些乱码使特定字符 Token 频率异常升高
      ↓  改变 Token 分布并增加无效计算，可能伴随损失异常
【推理/对齐层】  模型在生成特定类型内容时更容易出现乱码或格式异常
      ↓  表现为线上体验下降，触发用户反馈与版本复核
【最终代价】    模型版本被迫回滚，损失训练算力与市场窗口期
```

*代码清单2-1：噪声跨阶段传导示例*

这种"少量上游错误 → 中游分布异常 → 下游体验损失"的放大效应，可以理解为数据管线中的跨阶段误差传导。它的治理方案，是本章将要建立的统一质量闸门体系。

3. **经验无法沉淀（Experience Loss）**：由于没有统一的缺陷分类标准，每次模型出问题后的复盘结论往往停留在"数据太差了，下次要注意"。"太差"到底是因为重复率过高、领域配比失衡，还是基准污染？由于分类不清，这些教训无法转化为下一版清洗 pipeline 的具体规则修改。引入统一质量框架后，每次数据问题都能归类到明确缺陷类型（见 2.3 节），并对应修复算子和量化改进目标。复盘文档应从"数据太差了"变为"本次事故根因：重复率超过项目阈值；修复方案：按领域重新校准去重阈值，下一版增量验证去重率复测"。


---

## 2.2 生命周期视角下的质量目标分层

统一质量语言的前提，是在生命周期的各个阶段建立明确的质量目标层级（见图2-1）。

![图2-1：生命周期视角下的多维度质量分层架构，展示不同阶段质量指标权重从规模、多样性转向真实性、帮助性](../../images/part1/Yu-Chap02-Fig01.svg)

*图2-1：生命周期视角下的多维度质量分层架构。来源：本书自绘；Alt text：预训练、指令微调、偏好对齐与 RAG 应用四个阶段的质量指标权重迁移。*

### 2.2.1 各阶段的目标差异

大模型训练链路中的每个阶段都有不同质量目标。预训练关注语料规模、多样性和低重复率；SFT 关注指令覆盖、格式合规和事实准确；偏好对齐关注对比信号和标注一致性；RAG 应用则关注知识时效、检索召回和证据可追溯性。

**预训练（Pre-training）阶段**是第一阶段，目标是建立广泛的语言、代码和知识表示。此时对语料的要求并不是每一句话绝对正确，而是规模足、多样性高、重复率低。这一阶段模型以无监督方式接触不同领域、语言风格和知识边界，构建基础表示能力。在这一阶段，一篇事实略有过时的科普文章通常不是主要风险，但同一篇 SEO 广告文如果在语料库里重复出现数千次，就会显著增加生成退化和记忆性过拟合风险。

**指令微调（SFT）阶段**是第二阶段，质量目标从"广度"收窄至"精度"：指令的多样性、回复格式的合规性以及推理链条的完整性，缺一不可。SFT 阶段对污染的敏感度通常高于预训练阶段，因为此时模型学习的是任务格式和交互行为；少量格式混乱或逻辑错误的样本，也可能在对应任务上造成可观测的退化。

**偏好对齐（RLHF/DPO）阶段**是第三阶段，核心质量目标是对比数据的有效性与价值观贴合度：chosen 答案必须和 rejected 答案之间有足够可分辨的质量差距 (Ouyang et al. 2022; Rafailov et al. 2023; Bai et al. 2022)，否则奖励信号过弱，模型难以学习稳定的人类偏好方向。

**RAG 应用落地阶段**是第四阶段，也是最贴近用户的一环。这里的质量指标转向时效性与检索精度：知识库中超过业务更新周期的文档比例、检索到的 Chunk 是否准确覆盖用户问题意图，以及 PDF 与表格解析是否存在字段错位。这些问题在前三个阶段并不总是显性出现，但在 RAG 场景中会直接影响最终回答质量。

### 2.2.2 离线、在线与业务质量的三角映射

然而，仅仅在各阶段分别定义质量目标还不够——一个成熟的数据工程框架必须进一步打通从数据到模型、再到真实业务的完整"指标链"，而不是让"数据质量好"和"线上效果好"成为两个彼此割裂的评价体系。

在工业界实践中，这条指标链被描述为一个**三角映射结构**。第一个顶角是**离线数据质量指标**，即在数据存储和处理阶段就能计算出的静态分数，包括去重率、PPL 分布均值、基准污染率等；这些指标不需要运行模型就能高效计算，适合在 CI/CD 流水线中自动触发检查。第二个顶角是**代理模型评测质量**，即将处理后的数据注入一个小规模代理模型（通常是 1B 级别）进行快速训练并测试，以基准测试得分衡量数据的实际训练价值——这一步是离线数据指标与最终模型效果之间不可缺少的"桥梁验证"。第三个顶角是**真实业务在线系统质量**，即模型上线后用户的真实留存率、满意度评分和转化指标。

理想状态下，三者应当呈现稳定的正相关关系。一旦这个三角形的某条边出现断裂——例如离线数据评分很高但代理模型分数没有提升，或代理模型分数很高但线上用户反馈很差——就是一个强烈的信号，说明当前评估框架在某个环节存在系统性设计缺陷，需要立刻剖析哪个指标与哪个指标之间发生了脱钩，并溯源至数据层的根因。


### 2.2.3 切面分层：样本级到系统级

质量评估还需要在"颗粒度"这个维度上做切面分层。不同粒度的质量问题，发现时机、修复成本和修复手段都截然不同。若混为一谈，容易出现修复手段与问题层级不匹配的情况。

最细粒度的是**样本级（Sample-level）**。这是数据管线中最早能检测的层级——这一条长文本是否包含 HTML 标签残余？这张图片与对应文字描述是否语义对齐？这个问答对中的答案是否与问题方向严重偏离？样本级问题量大但单条修复成本低，适合用自动化规则批量处理。

往上一级是**批次级（Batch-level）**。这一粒度关注的是一批次数据的整体统计分布特征：这个批次的领域采样配比是否与预设基线产生明显偏移？代码语料与自然语言的比例是否因为某个爬虫配额失效而发生骤变？批次级问题不会在单条样本上显现，只有在批次整体的统计画像上才能被发现，因此需要专门的滚动分布监控。

再往上是**数据集级（Dataset-level）**，关注的是整张训练集的宏观健康度：整个语料库的知识时间分布是否严重集中在某几年？有多大比例的内容在基准测试污染检测中被标记为高风险？各语种的比例是否符合多语言能力的训练需求？这一层级的问题是战略性的，通常由数据工程负责人在版本发布前以人工审查和报表复核的方式完成，而非依赖自动化流水线。

最后是**系统平台级（System-level）**，即数据管线这个工程实体本身的运行健康状态：某条 Kafka 消费队列是否出现了积压？某个版本的 MinHash 去重任务是否因为内存溢出（Out of Memory，OOM）而静默地提前退出，留下了大量未处理的重复数据？这一层的问题不在数据内容本身，而在于数据管线的工程质量监控，属于 DataOps 可观测性的核心关注点（第八篇将深入展开）。

---

## 2.3 缺陷分类与指标矩阵

要建立公共的治理动作，必须将那些模糊的“数据不好”翻译为具体、可测量的缺陷指标矩阵（见图2-2）。

![图2-2：大模型数据缺陷与质量指标交叉映射图，展示六类缺陷与准确度、一致性、多样性、覆盖度和可追溯性之间的关系](../../images/part1/Yu-Chap02-Fig02.svg)

*图2-2：大模型数据缺陷与质量指标交叉映射图。来源：本书自绘；Alt text：六类数据缺陷与准确度、一致性、多样性、覆盖度和可追溯性五项指标的交叉映射。*

该图展示六类缺陷与准确度、一致性、多样性、覆盖度和可追溯性之间的关系。

### 2.3.1 六类核心数据缺陷 (Six Core Defect Classes)

面向大模型训练的数据缺陷可归纳为以下六个核心维度，各维度均可关联相应的自动化检测方法：

**1. 庞杂噪声 (Noise)**

定义：包含 HTML 残余标签、乱码字符、无意义符号序列、base64 编码残片等，可能改变 Token 分布、增加无效计算并造成损失异常。若出现梯度 NaN，还需排查混合精度、激活尺度、优化器状态、数据长度和掩码。

代码清单2-2给出一个最小化的文本噪声比例检测示例。

```python
import re

def noise_score(text: str) -> float:
    """返回噪声比例；阈值需按语种、来源和抽检样本校准。"""
    # 检测 HTML 标签残余
    html_tags = len(re.findall(r'<[^>]+>', text))
    # 检测高比例非打印字符
    non_printable = sum(1 for c in text if not c.isprintable())
    # 检测连续重复符号 (如 !!!!!!!)
    repeat_symbols = len(re.findall(r'[^\w\s]{5,}', text))
    total = len(text) if text else 1
    return (html_tags * 10 + non_printable + repeat_symbols * 5) / total

# 示例：当 noise_score 超过项目校准阈值时，进入隔离或人工复核。
```

*代码清单2-2：文本噪声比例检测示例。生产环境中应补充语言、编码、HTML 解析器版本和异常样本抽检日志*

**2. 恶性重复 (Repetition)**

定义：同一内容（精确或近似）在训练集重复出现大量次数，模型被迫"背诵"这些片段，引起记忆性过拟合，推理时变成"复读机"。工业界一般用 MinHash LSH 进行近似去重。

代码清单2-3给出基于 MinHash LSH 的近似重复检测示例。

```python
import re
from datasketch import MinHash, MinHashLSH

def build_minhash(text: str, num_perm: int = 128) -> MinHash:
    m = MinHash(num_perm=num_perm)
    tokens = re.findall(r"[\u4e00-\u9fff]|[A-Za-z0-9_]+", text.lower())
    if not tokens:
        raise ValueError("text contains no valid tokens")
    if len(tokens) < 5:
        shingles = {" ".join(tokens)}
    else:
        shingles = {" ".join(tokens[i:i + 5]) for i in range(len(tokens) - 4)}
    for shingle in shingles:
        m.update(shingle.encode("utf-8"))
    return m

# 示例阈值仅用于演示；生产阈值需依据语种、任务和误杀成本校准。
calibrated_threshold = 0.8
lsh = MinHashLSH(threshold=calibrated_threshold, num_perm=128)
documents = {"doc-a": "模型训练需要稳定的数据质量", "doc-b": "稳定的数据质量支撑模型训练"}
for doc_id, text in documents.items():
    lsh.insert(doc_id, build_minhash(text))
candidate_ids = lsh.query(build_minhash("稳定的数据质量支撑模型训练"))
```

*代码清单2-3：MinHash LSH 近似重复检测示例*

短文本若直接生成空 shingle 集合，会得到相同的空 MinHash 签名并被误判为重复。示例将不足 5 个 Token 的非空文本作为单个 shingle；生产系统还应单独校准短文本去重策略，并记录空文本的过滤原因。

**3. 基准污染 (Benchmark Contamination)**

定义：爬虫不加筛选地将各类公开 AI 评测题库（GSM8K (Cobbe et al. 2021)、HumanEval (Chen et al. 2021)、MMLU (Hendrycks et al. 2021) 等）的原题及解答一并抓入预训练集，模型在基准测试上得分虚高（机械背诵而非推理）。针对该问题的自动化检测方案已有系统综述 (Shi et al. 2023; Golchin and Surdeanu 2024)。

代码清单2-4给出基准污染风险的 N-gram 重叠检测示例。

```python
# 基准污染检测: 计算 N-gram 重叠率
import re
from collections import Counter

def ngram_overlap(text: str, benchmark_ngrams: set, n: int = 13) -> float:
    """返回与基准题库的 13-gram 重叠比例"""
    words = re.findall(r"[\u4e00-\u9fff]|[A-Za-z0-9_]+", text.lower())
    text_ngrams = set(
        ' '.join(words[i:i+n]) for i in range(len(words) - n + 1)
    )
    overlap = len(text_ngrams & benchmark_ngrams)
    return overlap / max(len(text_ngrams), 1)

# 示例：当重叠率超过项目污染风险阈值时，标记为疑似污染并复核。
```

*代码清单2-4：基准污染 N-gram 重叠检测示例。生产环境中应维护独立的评测集指纹库和人工复核流程*

**4. 系统偏差 (Bias)**

定义：由于数据抓取站点地域、语言或话题侧重，导致数据存在国别、性别、种族、意识形态等系统性知识偏见，模型在特定群体相关任务上表现失衡。

检测方案：数据代表性审计应按来源、语种、领域和群体分层统计覆盖与语境/共现，并对反事实样本进行人工风险评审；词频比只能作为排查线索，不能直接测量偏见。StereoSet (Nadeem et al. 2021) 或 WinoBias (Zhao et al. 2018) 用于评测模型行为，不能替代训练数据审计。

**5. 结构缺失 (Incompleteness)**

定义：长文本被截断（只有文章的前半段）、问答对中只有答案没有问题、多模态数据中图片缺少配套文字描述等。

代码清单2-5给出 SFT 样本结构完整性的基础检查示例。

```python
def check_completeness(sample: dict) -> list:
    """检查 SFT 样本的结构完整性"""
    issues = []
    instruction = sample.get("instruction")
    response = sample.get("response")
    if not isinstance(instruction, str) or not instruction.strip():
        issues.append('missing_instruction')
    if not isinstance(response, str):
        issues.append('invalid_response_type')
        return issues
    if len(response) < 20:
        issues.append('response_too_short')
    # 检查截断: 文本以中途句子结束（无标点结尾）
    resp = response
    if resp and resp[-1] not in '.!?。！？…"\'':
        issues.append('possibly_truncated')
    return issues
```

*代码清单2-5：SFT 样本结构完整性检测示例*

生产环境中应按任务类型补充 schema 校验、字段长度分布和抽样复核规则。

**6. 时效衰败 (Staleness)**

定义：知识库或预训练语料停留在某一时间截止点，无法回应截止日期之后发生的事实性变化。这在 RAG 应用场景中尤为高风险。

检测方案：为语料库中的每篇文档记录 `crawl_timestamp` 元信息，定期统计知识库中超过 N 个月未更新文档的占比。数据集文档化标准（如 Datasheets for Datasets）对元信息字段规范有详细指引 (Gebru et al. 2021)。当过期文档比例超过项目阈值时，发出时效衰败告警。

代码清单2-6给出基于文档时间戳计算时效衰减比例的示例。

```python
from datetime import datetime, timezone

def staleness_stats(docs: list, threshold_days: int = 180) -> dict:
    """返回超期比例和无法判定比例。"""
    now = datetime.now(timezone.utc)
    stale = invalid = 0
    for doc in docs:
        value = doc.get("crawl_timestamp")
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            stale += (now - parsed.astimezone(timezone.utc)).days > threshold_days
        except (AttributeError, TypeError, ValueError):
            invalid += 1
    total = len(docs)
    return {
        "staleness_ratio": stale / total if total else 0.0,
        "unknown_ratio": invalid / total if total else 0.0,
    }
# 示例：当 staleness_ratio 超过业务设定水位时触发知识库更新任务。
```

*代码清单2-6：知识库时效衰败检测示例。生产环境中应按领域、数据源和业务优先级设置不同阈值*

### 2.3.2 建立核心指标矩阵
指标必须明确计算对象、分母、数据源、置信区间、阈值来源和治理动作。表2-2给出最小定义矩阵；具体阈值由数据阶段、任务风险和历史基线校准。

*表2-2：核心质量指标最小定义矩阵。来源：本书整理。*

| 维度 | 计算对象与示例口径 | 主要阶段 | 阈值与治理动作 |
| :--- | :--- | :--- | :--- |
| 准确度 | 经独立证据或人工金标准核验的正确样本数 / 可判定样本数，同时报告抽样置信区间 | SFT、偏好、RAG | 按任务风险校准；低于阈值则隔离并复核来源 |
| 一致性 | Schema、问答、跨模态或上下游字段约束的通过率 | 全阶段 | 规则版本化；失败样本回到解析或标注环节 |
| 多样性 | 在已定义语种、领域、任务或难度变量上的覆盖与分布；熵只是可选统计量 | 预训练、SFT | 与目标配比和长尾下限比较，避免把熵等同多样性 |
| 覆盖度 | 目标场景集合中达到最小样本量或召回要求的场景比例 | SFT、RAG | 缺口进入定向采集或标注计划 |
| 可追溯性 | 可回溯到来源、处理配置和版本的样本数 / 总样本数 | 全阶段 | 缺少血缘的样本不得进入正式发布版本 |

### 2.3.3 指标间的博弈与冲突关系
没有完美的指标组合。强行提升某一指标，往往以另一指标下降为代价。例如：
*   **冗余度 vs 覆盖度**：在相同 shingle、归一化和 Jaccard 定义下，判重阈值越低通常越激进。阈值和簇内保留策略应按语种、领域与误杀成本校准。
*   **准确度 vs 时效性**：要求极高的人工专家级验证会大幅拉长生产周期，此时高质量语料产生时，可能对应的事实已经变更。

---

## 2.4 从评分卡到治理动作：自动洗筛闭环

质量评估框架最终需要落实为可执行的工程闸门（见图2-3）。数据发布评分卡（Data Release Scorecard）可将质量指标、发布条件和治理动作连接为闭环。

![图2-3：数据评分卡驱动的自动截断与治理流，展示硬闸门、软闸门、人工复核和回滚动作](../../images/part1/Yu-Chap02-Fig03.svg)

*图2-3：数据评分卡驱动的自动截断与治理流，展示硬闸门、软闸门、人工复核和回滚动作。来源：本书自绘；Alt text：数据评分卡驱动的硬闸门、软闸门、人工复核与回滚动作流转。*

### 2.4.1 数据评分卡的设计与落地

评分卡是由一套规则脚本和校验模型综合得出的"数据体检报告"。其核心设计原则是：**客观可重复计算、阈值基线配置化、面向动作拦截**。在正式发布任意版本的训练数据集之前，评分卡脚本必须被强制触发，并将评估结果序列化为标准 JSON 格式存档。代码清单2-7给出一个发布评分卡 schema 示例。

```json
{
  "dataset_id": "sft_zhcn_legal_v2.3",
  "evaluation_timestamp": "2024-11-15T10:23:45Z",
  "evaluator_version": "scorecard-v1.4.2",
  "sample_count": 84721,
  "scores": {
    "dedup_rate": {
      "value": 0.023,
      "threshold": 0.05,
      "status": "PASS",
      "method": "removed_sample_count / input_sample_count; MinHash LSH (5-token shingles, threshold=0.7, num_perm=128)"
    },
    "noise_score_p95": {
      "value": 0.067,
      "threshold": 0.10,
      "status": "PASS",
      "method": "HTML tag density + non-printable char ratio"
    },
    "benchmark_contamination": {
      "value": 0.0031,
      "threshold": 0.005,
      "status": "PASS",
      "method": "13-gram overlap; reported separately by benchmark and language"
    },
    "format_compliance_rate": {
      "value": 0.9712,
      "threshold": 0.95,
      "status": "PASS",
      "method": "Regex schema validator (instruction+response fields)"
    },
    "staleness_ratio": {
      "value": 0.12,
      "threshold": 0.30,
      "status": "PASS",
      "method": "now_utc - crawl_timestamp_utc > 180 days; invalid timestamps reported separately"
    },
    "toxicity_p99": {
      "value": 0.041,
      "threshold": 0.05,
      "status": "PASS",
      "method": "Perspective API (TOXICITY attribute)"
    }
  },
  "overall_status": "PASS",
  "gate_decision": "APPROVED_FOR_TRAINING",
  "reviewer": "ci-bot@dataops.internal",
  "comments": "All hard gates passed. Soft gate: staleness_ratio=0.12 within safe range."
}
```

*代码清单2-7：SFT 数据集发布评分卡 JSON 示例*

字段、阈值和状态均为说明性样例，生产环境应按数据集类型、业务风险和历史分布校准。

代码清单2-8展示了在 CI/CD 中触发评分卡的 GitHub Actions 工作流。

```yaml
# .github/workflows/data_quality_gate.yml
name: Data Quality Gate

on:
  push:
    paths:
      - 'datasets/sft/**'   # 每次 SFT 数据集更新时触发

jobs:
  quality_check:
    runs-on: ubuntu-latest
    permissions:
      contents: read
    steps:
      - uses: actions/checkout@v4

      - name: Run Data Scorecard
        run: |
          python scripts/run_scorecard.py \
            --dataset datasets/sft/latest/ \
            --config configs/scorecard_sft.yaml \
            --output reports/scorecard_$(date +%Y%m%d).json

      - name: Check Gate Decision
        run: |
          DECISION=$(python -c "
          import json
          with open('reports/scorecard_$(date +%Y%m%d).json') as f:
              d = json.load(f)
          print(d['gate_decision'])
          ")
          if [ "$DECISION" != "APPROVED_FOR_TRAINING" ]; then
            echo "Data quality gate FAILED: $DECISION"
            exit 1
          fi
          echo "Data quality gate PASSED"

      - name: Upload Scorecard Report
        uses: actions/upload-artifact@v4
        with:
          name: scorecard-report
          path: reports/scorecard_*.json
```

*代码清单2-8：与 CI/CD 流水线集成的 GitHub Actions 示例*

该片段用于展示质量闸门触发方式，生产环境应补充凭证管理、日志留存和失败回滚策略。

通过以上集成，每次数据变更都会运行评分卡检查。只有在分支保护或 ruleset 中把该工作流配置为 required status check，失败才会阻止 PR 合并；生产环境还应按供应链策略固定 action 的可信版本或 commit。



### 2.4.2 质量阈值、阻断闸门设计与回退 (Rollback)
当新爬取的一批 100G 增量数据到达流水线时：
*   **硬闸门（Hard Gates）**：如果发现基准污染率大幅上升、或命中安全黑名单字典，立刻在此阶段（Stage）进行阻断，禁止流入下一级并自动触发告警（PagerDuty）。
*   **软闸门（Soft Gates）**：如果文本复杂度、长度分布或领域比例相对上一版本出现明显偏移，暂时封存待人工确认，这被称为“灰度冻结”。
一旦确认数据导致训练中或上线后的模型退化，回滚对象必须包括不可变数据版本、处理配置、受影响训练步区间、训练 checkpoint 与 optimizer state、评测报告、模型注册表版本和部署版本；仅切回数据指针不能撤销已写入模型权重的影响。

### 2.4.3 将告警转化为修复动作
发现分数异常后，需要将告警映射为标准化修复动作。若是污染率告警，则启动 N-gram 反向过滤剔除作业；若是格式校验失败（如某批次数据缺失字段），则阻断导入并定位到原始爬虫解析脚本节点，重新抽取 ETL 字段。只有让告警直接驱动对应的清洗算子，治理才能形成闭环体系。

---

## 2.5 跨阶段传导与放大案例

本节通过两个匿名化复合案例分析数据缺陷的跨阶段传导机制。案例中的时间线和指标仅用于呈现排障逻辑，不代表任何公开项目的真实事件记录。

### 2.5.1 案例回放一：预训练语料的“隐性语法漂移”
某预训练项目在训练后期出现代码生成能力退化，并开始生成异常空白字符。
**溯源分析**：团队追溯近期数据接入记录，发现语言识别与清洗链路中的 HTML 过滤器升级后改变了 `<pre>` 标签的解析行为，使带有特殊缩进字符的网页源码比例显著上升。由于一致性指标没有设置历史基线检查，该变化未在数据接入阶段被发现，最终表现为训练分布漂移。
**教训与复盘**：批次级（Batch-level）质量控制需要持续监测字符、Token 和来源分布，并将依赖版本变更纳入数据血缘。团队据此增加了滚动 N-gram 分布监测和依赖版本锁定机制。

### 2.5.2 案例回放二：SFT 合成评测自引用导致“离线高分，线上失效”
金融知识问答模型在使用某批次私有研报进行 SFT 后，离线评估集上的 ROUGE 和 BLEU 得分明显高于基线模型；但上线后的人工复核发现，模型在处理长尾公司研报时频繁生成错误财务数据。
**溯源分析**：SFT 使用的研报问答对由弱模型生成，抽检发现表格拆分错误造成大量财务数字错位。离线评估集由相同流程生成，因此评估数据与训练数据共享同一类解析缺陷，ROUGE 和 BLEU 得分高估了真实能力。
**教训与复盘**：这个案例说明，自引用评估和离线上线指标割裂会显著放大风险。在这一版后，团队引入了**独立金标准评估集（Gold Standard Set）**，由人类专家独立编写，不参与任何模型合成或生成链路，并作为上线前的否决性评估集。

**完整排障时间线（案例一）**

以下时间线为匿名化复合案例，用于说明批次漂移的定位过程；其中版本号、比例和评测数值均为示意性参数，不应作为公开项目结果引用。

- **T+0 天**：内测用户反馈 Python 代码生成出现诡异缩进，运行后立即报 `IndentationError`
- **T+1 天**：算法团队推测是温度参数（Temperature）问题，调整后无效
- **T+2 天**：数据团队被拉入，调取最近 3 个 Checkpoint 的数据批次 diff
- **T+3 天**：发现第 6 批次（约 1.2T Tokens）接入时，HTML 过滤器依赖包从 v2.3.1 升级至 v2.4.0，新版本改变了`<pre>` 标签的处理逻辑，原本应保留的代码缩进被误转换为非标准空格
- **T+3 天**：定量验证：新批次中 `\t`、连续空格和不可见 Unicode 空白符的比例显著偏离历史基线，触发批次漂移告警
- **T+5 天**：锁定依赖版本，重处理第 6 批次数据，从受污染前的 Checkpoint 重启训练（损失约 4 天算力）
- **T+12 天**：修复后，代码类冻结评测集恢复到污染前基线区间

根本原因：批次级缺乏滚动分布平稳性监控。如果在每批数据接入时都能自动对比关键字符频率的 Z-score 变化，并将超过项目水位线的异常波动触发告警，这次事故在 T+0 就有机会被拦截。代码清单2-9给出一个批次级缩进字符漂移检测示例。

```python
def detect_tab_drift(prev_texts, curr_texts, z_threshold=2.0):
    import re

    def batch_stats(texts):
        ratios = []
        for text in texts:
            tabs = text.count("\t")
            spaces = text.count(" ")
            unicode_spaces = len(re.findall(r"[\u00a0\u2000-\u200b\u3000]", text))
            whitespace = tabs + spaces + unicode_spaces
            ratios.append(tabs / max(whitespace, 1))
        mean = sum(ratios) / max(len(ratios), 1)
        var = sum((r - mean) ** 2 for r in ratios) / max(len(ratios), 1)
        return mean, var ** 0.5

    prev_mean, prev_std = batch_stats(prev_texts)
    curr_mean, _ = batch_stats(curr_texts)
    z_score = abs(curr_mean - prev_mean) / max(prev_std, 1e-6)
    return {
        "prev_tab_ratio": prev_mean,
        "curr_tab_ratio": curr_mean,
        "z_score": z_score,
        "alert": z_score > z_threshold,
    }
```

*代码清单2-9：批次级缩进字符漂移检测示例。生产环境中应将告警阈值改为基于历史分布的统计阈值*

**完整排障时间线（案例二）**

以下时间线同样为匿名化复合案例。财务表格错位、评测集自引用和人工金标准隔离是真实工程风险类型；具体比例和样本量不对应任何公开项目。

- **T+0 天**：上线后，多位用户反映财报数据与官网披露不符
- **T+1 天**：运营团队复核问题样本，发现大部分涉及表格数据（营收、EPS 等）
- **T+2 天**：数据团队抽检含财务表格样本，发现多列 PDF 表格存在行列错位。根因是弱模型解析表格时，列与列之间数字发生错误行对齐。
- **T+3 天**：进一步发现离线评估集也是由同一套弱模型生成的，自动指标高估了系统真实能力。
- **T+5 天**：应急处理：停止弱模型自动生成财务类 QA，改为人工标注；对含财务数字的 RAG Chunk 增加人工复核标记
- **T+14 天**：引入与训练链路物理隔离的独立金标准评估集。修复后，自动指标不再单独作为上线依据，含数字问答的人工事实性评测成为否决性指标。

**核心教训**：**自引用评估（Self-referential Evaluation）** 是 RAG 与合成数据场景中的高风险问题。独立金标准评估集应满足三项要求：(1) 人类专家独立编写；(2) 与训练数据管线物理隔离；(3) 每次数据集迭代发布后，金标准集结果必须列入评分卡，作为上线否决指标。


---

## 2.6 面向后续工程的数据质量契约

本章建立的数据质量框架构成后续篇章共用的工程契约。

*   **第二篇（文本预训练）和第三篇（多模态数据工程）**：清洗、去重、解析和对齐环节将复用本章定义的指标口径，并结合语种、模态和数据来源校准阈值。
*   **第四篇（指令微调与偏好数据）和第五篇（合成数据工程）**：指标矩阵将进一步映射为 SFT 数据验证、偏好信号检查、合成数据审计、模型评分和人工复核规则。
*   **第八篇（数据运营与平台建设）**：指标库、质量闸门、数据版本和回滚对象将进入平台的监控、告警与发布流程。

这些映射使同一质量概念能够在不同数据阶段保持可比和可追溯。第3章将在此基础上讨论承载指标计算、版本管理和治理动作的 AI 原生数据基础设施。

---

## 本章小结

本章建立了覆盖预训练、指令微调、偏好对齐和 RAG 应用的数据质量语言，并从样本、批次、数据集和系统平台四个层级定义质量对象。六类缺陷分类用于定位噪声、重复、污染、偏差、结构缺失和时效问题；指标矩阵进一步要求每项指标明确计算对象、分母、阈值来源和治理动作。

数据评分卡把质量检测结果转换为发布决策，硬闸门、软闸门和回滚对象则使治理动作可以执行和追溯。阈值不能脱离语种、任务、风险等级和历史基线直接复用；涉及敏感信息、自动化决策或公开发布时，还应保留人工复核、版本冻结、权限控制和异常回滚机制。

两个匿名化复合案例表明，数据缺陷可能跨阶段传导，而同源生成的训练集与评测集会高估真实能力。因此，质量评估需要同时覆盖数据代理指标、独立模型评测和业务结果，并通过版本、血缘和控制变量支持归因。

## 参考文献

Cohen J (1960) A Coefficient of Agreement for Nominal Scales. Educational and Psychological Measurement 20(1):37-46. https://doi.org/10.1177/001316446002000104.

Lees A, Tran V Q, Tay Y, Sorensen J, Gupta J, Metzler D, Vasserman L (2022) A New Generation of Perspective API: Efficient Multilingual Character-level Transformers. In: Proceedings of the 28th ACM SIGKDD Conference on Knowledge Discovery and Data Mining, pp 3197-3207. https://doi.org/10.1145/3534678.3539147.

Nadeem M, Bethke A, Reddy S (2021) StereoSet: Measuring Stereotypical Bias in Pretrained Language Models. In: Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics, pp 5356-5371. https://doi.org/10.18653/v1/2021.acl-long.416.

Zhao J, Wang T, Yatskar M, Ordonez V, Chang K W (2018) Gender Bias in Coreference Resolution: Evaluation and Debiasing Methods (WinoBias). In: Proceedings of the 2018 Conference of the North American Chapter of the Association for Computational Linguistics, pp 15-20.

Ouyang L, Wu J, Jiang X, Almeida D, Wainwright C, Mishkin P, Zhang C, Agarwal S, Slama K, Ray A, Schulman J, Hilton J, Kelton F, Miller L, Simens M, Askell A, Welinder P, Christiano P F, Leike J, Lowe R (2022) Training Language Models to Follow Instructions with Human Feedback. Advances in Neural Information Processing Systems 35:27730-27744. arXiv:2203.02155.

Rafailov R, Sharma A, Mitchell E, Manning C D, Ermon S, Finn C (2023) Direct Preference Optimization: Your Language Model Is Secretly a Reward Model. Advances in Neural Information Processing Systems 36:53728-53741. arXiv:2305.18290.

Chen M, Tworek J, Jun H, Yuan Q, Pinto H P d O, Kaplan J, Edwards H, Burda Y, Joseph N, Brockman G, Ray A, Puri R, Krueger G, Petrov M, Khlaaf H, Sastry G, Mishkin P, Chan B, Gray S, Ryder N, Pavlov M, Power A, Kaiser L, Bavarian M, Winter C, Tillet P, Such F P, Cummings D, Plappert M, Chantzis F, Barnes E, Herbert-Voss A, Guss W H, Nichol A, Paino A, Tezak N, Tang J, Babuschkin I, Balaji S, Jain S, Saunders W, Hesse C, Carr A N, Leike J, Achiam J, Misra V, Morikawa E, Radford A, Knight M, Brundage M, Murati M, Mayer K, Welinder P, McGrew B, Amodei D, Sutskever I, Zaremba W (2021) Evaluating Large Language Models Trained on Code (HumanEval). arXiv preprint arXiv:2107.03374.

Cobbe K, Kosaraju V, Bavarian M, Chen M, Jun H, Kaiser L, Plappert M, Tworek J, Hilton J, Nakano R, Hesse C, Schulman J (2021) Training Verifiers to Solve Math Word Problems (GSM8K). arXiv preprint arXiv:2110.14168.

Hendrycks D, Burns C, Basart S, Zou A, Mazeika M, Song D, Steinhardt J (2021) Measuring Massive Multitask Language Understanding (MMLU). In: International Conference on Learning Representations.

Albalak A, Elazar Y, Xie S M, Longpre S, Lambert N, Wang X, Muennighoff N, Hou B, Pan L, Jeong H, Raffel C, Chang S, Hashimoto T, Wang W Y (2024) A Survey on Data Selection for Language Models. arXiv preprint arXiv:2402.16827.

Longpre S, Yauney G, Reif E, Lee K, Roberts A, Zoph B, Zhou D, Wei J, Robinson K, Mimno D M, Ippolito D (2023) A Pretrainer's Guide to Training Data: Measuring the Effects of Data Age, Domain Coverage, Quality, and Toxicity. arXiv preprint arXiv:2305.13169.

Shi W, Ajith A, Xia M, Huang Y, Liu D, Blevins T, Chen D, Zettlemoyer L (2023) Detecting Pretraining Data from Large Language Models. arXiv preprint arXiv:2310.16789.

Golchin S, Surdeanu M (2024) Time Travel in LLMs: Tracing Data Contamination in Large Language Models. In: International Conference on Learning Representations.

Gebru T, Morgenstern J, Vecchione B, Vaughan J W, Wallach H, Daumé H, Crawford K (2021) Datasheets for Datasets. Communications of the ACM 64(12):86-92. https://doi.org/10.1145/3458723.

Bai Y, Kadavath S, Kundu S, Askell A, Kernion J, Jones A, Chen A, Goldie A, Mirhoseini A, McKinnon C, Chen C, Olsson C, Olah C, Hernandez D, Drain D, Ganguli D, Li D, Tran-Johnson E, Perez E, Kerr J, Mueller J, Ladish J, Landau J, Ndousse K, Lukosuite K, Lovitt L, Sellitto M, Elhage N, Schiefer N, Mercado N, DasSarma N, Lasenby R, Larson R, Ringer S, Johnston S, Kravec S, El Showk S, Fort S, Lanham T, Telleen-Lawton T, Conerly T, Henighan T, Hume T, Bowman S R, Hatfield-Dodds Z, Mann B, Amodei D, Joseph N, McCandlish S, Brown T, Kaplan J (2022) Constitutional AI: Harmlessness from AI Feedback. arXiv preprint arXiv:2212.08073.

Nait Saada T, Bethune L, Klein M, Grangier D, Cuturi M, Ablin P (2025) The Data-Quality Illusion: Rethinking Classifier-Based Quality Filtering for LLM Pretraining. arXiv preprint arXiv:2510.00866.
