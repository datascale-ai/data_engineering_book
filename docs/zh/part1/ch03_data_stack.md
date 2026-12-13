# 第3章：AI 原生数据栈与成本治理

<div class="chapter-authors">於俊；王柯；陈长汶</div>

## 摘要

本章讨论支撑大模型数据工程的 AI 原生数据栈与成本治理方法。与传统数仓主要服务分析查询不同，LLM 数据栈的目标是稳定、低成本地向训练和应用链路提供可追溯、可评估、可版本化的数据资产。章节首先比较传统数据仓库与大模型数据栈在目标、工作负载和成本约束上的差异；随后将数据栈拆解为采集接入、处理编排、存储索引、评测运营和治理安全五个层级，并讨论 Spark、Ray Data、Iceberg、对象存储、向量数据库、DVC 与 MLflow 等工具的适用边界。最后，本章给出成本模型、投资回报率（return on investment，ROI）决策框架和三类团队架构方案，帮助读者在初创、中型和大型组织中选择与阶段匹配的数据基础设施。

## 关键词

AI 原生数据栈；数据基础设施；Ray Data；Apache Iceberg；对象存储；成本治理；DataOps

## 学习目标

- 区分传统数仓与 LLM 数据栈在目标和工作负载上的差异。
- 理解 AI 原生数据栈的五层架构及其关键接口。
- 掌握数据获取、处理、标注、存储、推理服务以及训练 I/O 引起的增量成本。
- 根据团队规模选择轻量栈、平台化栈或多租户数据平台方案。

## 开篇场景：数据平台缺少治理时的风险

你刚以数据负责人的身份加入一家完成 B 轮融资的大模型创业公司。接手后的第一周，你做了一次数据基础设施摸底，发现语料数据零散地分布在 50 多台工程师的本地硬盘上，格式包括 `.txt`、`.json`、`.csv`、`.parquet`，缺少统一规范；每次处理新数据，都由工程师手工编写 Python 脚本在单机上运行，一份 500 GB 文件跑三天是常态；三个月前还曾因为文件路径错误覆盖关键 SFT 数据集，而该数据没有备份和版本记录。首席执行官（chief executive officer，CEO）问你：一个月后公司计划开始第一轮数百亿参数量级的基座模型预训练，数据平台能否支撑？

这个场景并非夸张的极端案例。在许多快速成立的大模型团队中，这种状态在早期较为常见：算法和模型架构通常是团队最优先关注的焦点，数据基础设施则容易被视为短期可延后的工作，直到关键数据丢失、训练集群因数据 I/O 成为瓶颈，或合规审计发现训练数据来源不清，团队才被迫进行紧急基础设施建设。

这种被动建设方式成本较高，因为团队需要在业务压力、训练窗口和合规风险同时存在的条件下补齐平台能力。

## 3.1 AI 原生数据栈为什么不同于传统数仓

企业数据基础设施常由 Hadoop、Hive、Spark、关系型数据库、数据仓库及商业智能（business intelligence，BI）系统组成。这些成熟能力仍可复用于大模型数据工程，例如对象存储、分布式计算、编排、血缘和访问控制。需要调整的主要是数据对象、消费模式、质量目标和训练接口，而不是推倒重建整套基础设施。

### 3.1.1 目标根本不同：从"分析查询"到"训练供给"

传统数据仓库的重要目标之一是**分析与洞察**：把业务数据汇聚起来，通过 SQL 查询和 BI 工具支持经营分析。在这个目标下，数据通常强调查询性能、语义一致性、结构约束和可审计性。

LLM 数据栈还要面向训练、对齐、评测和应用检索等消费者，因而更关注训练吞吐、质量信噪比、样本级血缘、版本冻结以及大文件顺序读取。目标差异会改变分区、索引、缓存和发布方式，但许多底层组件仍与企业数据平台共用。

### 3.1.2 工作负载的本质差异

传统数仓的典型工作负载包括联机分析处理（online analytical processing，OLAP）、批量或流式数据集成和特征供给，规模可从 GB 延伸至 PB。LLM 数据工程的区别不在于规模必然更大，而在于长文本与多模态解析、全量去重、分词序列化和训练顺序读取等访问模式更突出。

LLM 数据栈的工作负载有着截然不同的特征结构：

**预训练数据处理**可能同时受计算、内存、网络、磁盘和对象存储请求限制。解析、哈希和部分分词通常偏 CPU 密集；近似去重可能受内存与 shuffle 限制；光学字符识别、视觉质量模型和嵌入生成可能偏 GPU 密集。工程选型应以代表性样本的 profiler 与端到端吞吐压测为依据。

**与 GPU 训练的输入输出（input/output，I/O）对齐**是另一个关键约束。模型训练期间，数据加载器（DataLoader）需持续供给批次；输入等待会降低加速器利用率。对象存储、并行文件系统、本地非易失性存储器（non-volatile memory express，NVMe）缓存以及网络方案各有边界，应根据样本大小、顺序或随机读取比例、并发度和训练拓扑压测，而不能预设某一种网络规格为普遍前提。

**在线推理与实时反馈的并存**进一步增加了系统复杂度。当模型上线运行推理业务时，用户交互数据（包括对话记录、满意度反馈、有价值的纠错案例）需要回流，经过清洗和标注后进入 SFT 或 RLHF 数据管线。这意味着数据栈必须同时支持离线批处理（预训练语料清洗）和低延迟在线写入（用户反馈回流）。这两种工作负载对存储和计算层的要求不同，需要在系统设计阶段明确隔离与协同方式。

### 3.1.3 成本约束的多维交织

在传统 BI 体系中，成本主要体现在**存储成本**和**查询计算成本**上。而在 LLM 数据体系中，四类成本形成了复杂的多维约束：

首先是**算力成本**（GPU/TPU 训练集群）。GPU 云价、租赁价和自建折旧会随地域、合约、供需、机型和利用率快速变化，因此书稿不宜写死单价。工程预算应按“GPU 小时数 × 单位 GPU 小时成本 × 有效利用率折损”核算。一次预训练或重训通常会消耗大量 GPU 小时，这意味着任何由于数据问题造成的训练中断或重启，代价都很高，也是 LLM 数据栈必须强调稳定性和可回滚性的根本原因。

其次是**数据处理成本**。大规模语料清洗任务在 CPU 或 GPU 集群上运行，成本由数据规模、解析复杂度、去重算法、质量模型推理、失败重试和中间数据写放大共同决定。如何通过精细调度（如使用 Spot 实例）和算法优化（如 MinHash (Broder 1997) 近似去重替代全量两两比较）来降低单次处理成本，是工程化必须考量的核心命题。

第三是**标注与人工成本**。高质量的 SFT、偏好和安全样本需要具备专业背景的标注员手工撰写或复核，单位成本取决于领域难度、样本长度、质检比例、返修率和地区劳动力价格。对于医学、法律、金融等高风险领域，专家复核成本很容易成为整个数据工程预算中占比最高的单项。

最后是**存储成本**。对象存储、块存储和归档存储的价格随云厂商、区域、折扣、访问模式和取回费用变化。预算时应区分热数据、中间产物、可复现实验快照和长期归档数据，并分别计算容量费、请求费、跨区流量费和取回费。如何在数据的全生命周期内合理规划冷热分层（Hot / Warm / Cold），避免为已不再使用的历史数据支付高额活跃层存储费用，是成本治理的重要课题（将在 §3.3 深入展开）。

---

## 3.2 数据栈五层拆解

在明确了 AI 原生数据栈与传统数仓的本质差异之后，我们可以开始系统性地建立这套体系的架构蓝图（见图3-1）。一套完整的 LLM 数据栈，从底到顶可以拆解为五个功能层级，每一层都有其核心职责和关键的技术选型决策。

![图3-1：AI原生数据栈五层架构，展示采集接入、处理编排、存储索引、评测运营和治理安全层之间的数据流](../../images/part1/Yu-Chap03-Fig01.svg)

*图3-1：AI 原生数据栈五层架构*

### 3.2.1 采集接入层：让数据从"到处都是"变为"有据可查"

采集接入层是整个数据栈的入口，负责将散落在各个来源的数据以统一受控的方式纳入数据平台管理。这听起来是最"普通"的一层，但恰恰是整个体系中最容易被忽视、出了问题却代价最高的一层。

LLM 数据工程中的数据来源较为多元：公开网页快照或自建采集、代码托管平台、学术论文平台、获得明确授权的图书或数据库、企业内部文档，以及具备适当处理依据的用户反馈数据。公开可访问不等于获得训练、再分发或商业使用许可；接入前应逐项核验许可证、合同、权利保留、个人信息处理依据和适用法域。Books3 等授权状态存在争议的历史数据集只能作为风险案例，不应作为默认推荐来源。

接入层的核心工程挑战不是"如何拿到数据"（这主要是爬虫和 API 开发的工作），而是**如何在数据进入平台的第一时间，就建立起完整的元数据档案**。每一批接入的数据，必须在落盘的同时记录以下关键元信息：数据来源（source URL 或 API endpoint）、采集时间戳（用于时效性管理）、文件格式与版本、数据所有者或许可证类型（用于合规审计）、原始文件大小和文件数量，以及本次接入的任务 ID（用于断点续传和问题溯源）。没有这份元数据档案，数据进入平台后就如同"黑匣子"——你知道里面有数据，但你不知道它从哪里来、什么时候来、在哪个版本的清洗管线中被处理过。一旦出现问题，你根本无法溯源。

代码清单3-1给出了数据接入元数据登记示例。

```python
# 元数据登记示例：每次数据接入时自动写入元数据库
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import json

@dataclass
class DataIngestionRecord:
    ingestion_id: str          # 唯一任务ID
    source_name: str           # 数据来源名称 (如 "common_crawl_2024_04")
    source_url: str            # 原始抓取URL或API端点
    source_captured_at: str    # 源数据采集时间 (ISO 8601)
    registered_at: str | None  # 平台登记时间，由系统写入
    license_type: str          # 许可证类型 (如 "CC-BY-4.0", "Unknown", "Proprietary")
    file_format: str           # 文件格式 (如 "jsonl", "parquet", "warc")
    raw_file_count: int        # 原始文件数量
    raw_size_bytes: int        # 原始数据大小（字节）
    s3_prefix: str             # 落盘的对象存储路径前缀
    crawl_agent: str           # 采集脚本版本号

def register_ingestion(record: DataIngestionRecord, metadata_db_path: str):
    """演示性地追加写入 JSONL；生产环境应使用带唯一约束的事务存储。"""
    record_dict = asdict(record)
    record_dict["registered_at"] = datetime.now(timezone.utc).isoformat()
    with open(metadata_db_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record_dict, ensure_ascii=False) + "\n")
```

*代码清单3-1：数据接入元数据登记示例。生产环境中应写入事务型元数据库，并补充权限、审计和幂等控制*

### 3.2.2 处理编排层：数据工厂的流水线调度中枢

数据进入平台后，需要经历一系列串行的处理步骤，才能从原始的"毛坯数据"转化为可以直接送入训练的"精加工数据"。这些处理步骤通常包括：HTML 标签剥离与文本提取、语言识别与过滤、基于规则的噪声过滤（去除 URL 密集、广告语段等低质文本）、近似去重（MinHash LSH）、精确去重（精确匹配）、质量评分（PPL 打分或基于分类器的质量筛选）、以及最终的分词序列化。

处理编排层要解决的核心工程问题是：如何让这些步骤在数千个并行计算节点上高效执行，同时保证整个流水线的可观测性、可恢复性和可复现性。

目前工业界最主流的两种选择是 **Apache Spark** (Zaharia et al. 2016) 和 **Ray Data** (Moritz et al. 2018)，两者在设计哲学和适用场景上存在根本性的差异：

表3-1汇总了相应的对比和工程要点。

*表3-1：Apache Spark vs Ray Data 核心特性对比*

| 对比维度 | Apache Spark | Ray Data |
| :--- | :--- | :--- |
| **核心语言运行时** | Scala/Java 为核心；PySpark 跨语言用户自定义函数可能产生序列化开销 | Python 原生；仍可能产生对象序列化、进程通信和格式转换开销 |
| **执行模型** | DataFrame 惰性执行；窄依赖可流水化，shuffle 等边界可能物化 | Dataset 惰性或流式执行；重分区、全局算子和资源压力下也可能物化或溢写 |
| **GPU 计算支持** | 可调度 GPU 资源；RAPIDS Accelerator 可加速部分 SQL/DataFrame 算子 | 支持为算子声明 GPU 资源并调用 GPU 模型，需控制批大小和放置策略 |
| **内存使用模式** | 受缓存、shuffle、广播和序列化策略影响 | 受对象存储、流水线重叠、反压和 spill 策略影响；需以压测比较 |
| **SQL 与 BI 生态** | Spark SQL 极为成熟，兼容 Hive 元数据，生态完整 | SQL 支持较弱，没有成熟的 SQL 查询接口 |
| **容错与稳定性** | 经过十余年 PB 级生产验证，稳定性成熟 | 相对年轻，大规模部署的推荐实践积累少于 Spark |
| **典型代码风格** | 函数式（map/filter/groupBy 的链式调用） | 声明式 pipeline（`ds.map_batches()` 的链式拓扑） |

选择取决于团队背景、数据规模、用户自定义函数类型、shuffle 模式、模型推理占比和已有运维体系。若管线包含大量 SQL 逻辑并依赖 Hive/Iceberg，Spark 通常更便于接入；若需要在 Python 数据处理中频繁调用模型，Ray Data 可简化部分接口。困惑度（perplexity，PPL）由语言模型计算，质量分类器输出的是分类或回归分数，两者不应混称。混合架构是否有收益仍需通过统一数据集和验收指标压测。

以下是一个典型的 Ray Data 数据清洗 pipeline 示例：

代码清单3-2给出了 Ray Data 清洗流水线示例。

```python
import ray
from ray.data import read_parquet

ray.init()

def remove_html_noise(batch):
    """去除 HTML 标签，计算噪声分数"""
    import re
    texts = batch["text"].tolist()
    cleaned = [re.sub(r'<[^>]+>', '', t) for t in texts]
    noise_scores = [(len(re.findall(r'<[^>]+>', t)) * 10) / max(len(t), 1)
                    for t in texts]
    batch["text"] = cleaned
    batch["noise_score"] = noise_scores
    return batch

def filter_quality(batch):
    """过滤低质量样本"""
    mask = (batch["noise_score"] < 0.1) & (batch["text"].str.len() > 100)
    return batch[mask]

# 构建清洗 pipeline
ds = (
    read_parquet("s3://my-bucket/raw/common_crawl/")
    .map_batches(remove_html_noise, batch_format="pandas")
    .map_batches(filter_quality, batch_format="pandas")
)

# 写出到对象存储
ds.write_parquet("s3://my-bucket/processed/cc_cleaned/")
```

*代码清单3-2：Ray Data 清洗流水线示例。生产环境中应补充失败重试、指标上报、数据版本和输出校验*

### 3.2.3 存储索引层：三类数据的差异化存储策略

LLM 数据栈要同时管理三种性质截然不同的数据，每种数据对存储层的要求都不相同，因此存储索引层需要采用差异化的技术方案。

**文本语料与结构化标注数据**是体量最大的一类，包括清洗后的预训练语料（Parquet 格式）、SFT 样本集（JSONL 格式）和偏好对比数据集等。这类数据的读写模式是典型的批处理：大批量顺序写入（数据处理完成后整批落盘），大批量顺序读取（训练时 DataLoader 顺序扫描）。对象存储（AWS S3 / MinIO）是这类数据通常的推荐选择，但在其之上需要叠加一层数据湖表格式（Lakehouse Format）来解决版本管理和 ACID 事务的需求。

目前主流的三种数据湖格式各有其适用场景：

表3-2汇总了相应的对比和工程要点。

*表3-2：数据湖表格式选型对比*

| 特性 | Apache Iceberg | Delta Lake | Apache Hudi |
| :--- | :--- | :--- | :--- |
| **核心维护方** | Netflix → Apache 基金会 | Databricks（核心商业开源） | Uber → Apache 基金会 |
| **引擎兼容性** | Spark / Flink / Trino / DuckDB / StarRocks（最广泛） | 主要 Spark，其他需适配层 | Spark / Flink / Presto |
| **ACID 事务** | 完整支持 | 完整支持 | 支持（以 upsert/delete 见长） |
| **时间旅行查询** | 完整支持（按版本号或时间戳） | 完整支持 | 支持（较轻量） |
| **Schema 演进** | 支持（列添加/重命名/删除） | 支持 | 支持 |
| **推荐使用场景** | 多引擎混用、追求厂商中立的团队 | 深度使用 Databricks 生态的团队 | 有高频 upsert 需求（如实时知识库更新）的团队 |

对于需要多引擎协同和对象存储扩展性的 LLM 数据工程场景，**Apache Iceberg** (Apache Software Foundation 2024) **+ S3**是常见的优先候选方案，原因是其引擎中立性——它允许工程团队同时以 Spark 执行海量清洗处理、以 DuckDB 进行轻量数据探查分析，而无需迁移数据，也不受单一商业厂商锁定。

**向量数据（Embeddings）**是第二类存储需求，主要服务于检索增强生成（retrieval-augmented generation，RAG）场景。嵌入模型或独立 embedding 服务负责把文本分块转换为向量；向量数据库负责向量及元数据的持久化、索引、过滤和近似最近邻（approximate nearest neighbor，ANN）检索 (Malkov and Yashunin 2020)。选型时需考虑向量规模、过滤条件、更新频率、混合检索需求和运维能力，并记录 embedding 模型、预处理和索引版本；模型变更后通常需要重新嵌入和重建或迁移索引。

**模型 Checkpoint 与实验产物**是第三类，包括训练过程中保存的模型权重文件（动辄数百 GB）、TensorBoard 或 W&B 的训练日志、以及 Tokenizer 配置等。这类数据量大、访问频率不均匀（训练中频繁写入，训练后几乎只读），适合以对象存储为主存储，配合 DVC（Data Version Control）(DVC 2024) 或 MLflow Artifacts 做版本追踪。

代码清单3-3给出了使用 DVC 追踪数据集版本的命令示例。

```bash
# 使用 DVC 为数据集建立版本追踪
dvc init
dvc remote add -d storage s3://example-bucket/dvc-cache
dvc add datasets/sft/v2.3/  # 将数据集目录纳入 DVC 追踪
git add datasets/sft/v2.3.dvc .gitignore
git commit -m "feat: add SFT dataset v2.3 (84k samples, legal domain)"
dvc push  # 在凭证和权限已配置后，将数据推送到默认远端
# 其他工程师可用 dvc pull 拉取完全相同的数据
```

*代码清单3-3：使用 DVC 追踪数据集版本的命令示例*

生产环境中应配合远程对象存储权限、数据哈希校验和发布审批。

### 3.2.4 评测运营层：让数据质量"可见"

评测运营层的职责是为整个数据平台提供可观测性（Observability）——让团队能够实时看到数据管线的运行状态、数据质量的变化趋势，以及各类实验的追踪记录。它是数据飞轮得以持续转动的"仪表盘"。

一个成熟的评测运营层至少应当覆盖四个维度。**数据质量看板**展示每一批次数据的核心质量指标（去重率、PPL 分布、噪声比例、基准污染率），并支持与历史基线的对比，一旦某项指标偏离基线超过设定阈值，立即触发告警。**管线运行监控**追踪数据处理作业的任务完成率、处理速度（文档/秒）、失败重试次数和资源消耗（CPU/内存/网络），确保没有"静默失败"的情况（即任务在报错时没有触发告警，悄悄跳过了大批数据）。生产级机器学习系统中的数据管线技术债务问题已有系统研究 (Sculley et al. 2015)；一站式云原生数据处理平台（如 Data-Juicer 2.0，Chen et al. 2025）可支持 100+ 算子和 TB 级多模态数据的可重现 YAML 化处理管线。**数据抽检工具**提供随机抽样和人工审阅界面，允许数据工程师定期对各节点的输出数据进行人工"望闻问切"，发现自动化检测无法捕捉的系统性质量问题。**实验追踪**则将数据集版本与模型训练实验进行绑定记录，确保每一个模型训练实验都能准确追溯到使用了哪个版本的数据集、哪套清洗配置，这是保证实验可复现性的基础。

### 3.2.5 治理安全层：数据也需要"合规档案"

随着 GDPR、中国《个人信息保护法》等数据隐私法规的趋严，以及 LLM 训练数据版权问题引发的多起诉讼（如 OpenAI 被多家媒体起诉、Stability AI 被Getty Images起诉），治理安全层已经从"可选的未来规划"变成了"必不可少的当下要求"。

治理安全层的核心功能包括：**版权与许可证管理**，记录每批数据的许可证、合同依据、权利保留和允许用途；`robots.txt` 只能作为站点采集控制信号，不能证明版权许可、隐私同意或训练用途合法。**个人身份信息（personally identifiable information，PII）检测与脱敏**应结合命名实体识别、规则、抽样复核和误报/漏报评估。**基于角色的访问控制（role-based access control，RBAC）**应与数据分级、最小权限、审计日志和删除请求机制配套。**数据血缘追踪**则记录来源、处理配置、发布版本和下游使用范围，为审计、撤回和重处理提供证据（大规模数据集来源审计参见 Longpre et al. 2024）。

---

## 3.3 成本模型与预算治理

大模型数据工程的成本结构远比传统数据工程复杂。很多团队在项目立项时，只将算力（GPU 租用费用）纳入预算核算，而将数据处理、标注和存储成本粗略归入杂项支出。项目执行到中期后，数据侧成本往往会明显超出原始预算。

### 3.3.1 五大成本维度全景拆解

LLM 数据工程的成本可以拆分为五个主要维度，理解每个维度的成本驱动因素是制定合理预算的基础。

**数据获取成本**是第一项。这包括爬虫服务器的租用和带宽费用、付费购买的商业语料（如特定领域的专业数据库授权），以及 API 接口调用费用（如通过 Diffbot 或 Apify 等数据服务平台获取结构化网页内容）。云端 Spot 实例通常低于按需实例，但折扣幅度随区域、实例类型和供需变化而变化；预算中应显式记录价格来源和生效日期。

**数据处理成本**是第二项，也是最容易被低估的。一次完整语料清洗管线（包括解析、过滤、去重、质量评分）的成本取决于处理逻辑复杂度、数据规模、区域价格、重试次数和中间结果写放大。如果需要在数据处理中进行 ML 推理（如用 GPU 运行质量分类器），GPU 实例成本会进一步叠加。

**标注成本**是第三项，也往往是整个数据预算中占比最高的单项。专业领域的高质量 SFT 样本（如医学、法律、金融）需要具备相应领域背景的专家参与。实际成本需按标注规范、样本长度、质检比例、返修率、地区劳动力价格和保密要求重新核算。

**存储成本**是第四项。实际价格需以云厂商、区域、折扣和访问模式为准。如果不做冷热分层管理，让大量已处理完毕的中间产物继续占用活跃层存储，长期累计的费用会持续上升。

**推理服务成本**是第五项，用于在数据处理阶段调用强模型进行质量评估、合成数据生成或自动化标注。预算应按输入 token、输出 token、图片/音频/视频单价、重试率、缓存命中率和并发限流共同估算。若为海量样本进行质量打分，仅 API 费用就可能成为主要成本之一，因此需要通过抽样、级联评估和缓存策略进行规划。

### 3.3.2 训练前、中、后的分阶段成本核算

更实用的成本核算框架是按训练生命周期的三个阶段来分解：

在**训练前**阶段，数据获取和处理通常是主要成本。应把数据规模、算子画像、云价或折旧、集群利用率、失败重试率、网络流量和运维人力代入同一模型，并以代表性样本测得单位数据成本。Spot、自建或长期租用集群的盈亏平衡点随地域、折扣、任务可中断性和团队能力变化，不能仅按 Token 数给出固定阈值。

在**训练中**阶段，算力成本占主导，但数据 I/O 的质量直接影响 GPU 利用率，进而影响实际算力成本。若训练进程长期等待 DataLoader 或远程存储，在相同有效计算量下就需要更长训练时间。因此，数据 I/O 优化通常具有较高 ROI。

在**训练后**阶段，模型评测、数据版本归档和知识库维护（RAG 更新）形成持续性成本。此时的重点是建立清晰的数据生命周期策略：已进入正式版本的数据集可迁移至低频访问存储层；临时实验用中间数据集可设置 30 天自动删除策略；只保留有明确标记和说明的最终版本数据集。低频访问存储的具体单价与取回费用变化较快，应以 2026-06 之后的云厂商公告为准。

### 3.3.3 ROI 决策框架

在面对多种数据质量提升方案时，工程师需要有一套量化的 ROI 决策框架来避免"感觉这个可能有用"这种直觉驱动的投入：

$$\text{数据工程 ROI} = \frac{\text{可归因的增量收益}}{\text{数据获取、处理、评测、标注、训练或重训、存储、推理、人员与合规的增量成本}}$$

例如，若某项法律领域 SFT 数据投入带来可统计显著的用户满意度提升，且该提升能够映射为留存、转化或人工审核成本下降，那么团队可以把增量收益与数据获取、标注、训练和上线成本进行对比，估算回收周期。这种量化分析思路，是避免数据工程陷入"感觉上做了很多工作但对模型能力没有贡献"的困境的关键工具。

将规划、监控、评估、优化和复盘五个治理环节映射到训练前、训练中和训练后三个阶段，即构成大模型团队的**成本治理闭环**（见图3-2）：

![图3-2：训练数据成本治理闭环图，展示预算规划、成本监控、ROI评估、优化决策和预算复盘的循环](../../images/part1/Yu-Chap03-Fig02.svg)

*图3-2：训练数据成本治理闭环图，展示预算规划、成本监控、ROI评估、优化决策和预算复盘的循环*

---

## 3.4 三类团队架构方案

没有一套数据栈架构可以适合所有团队规模和阶段。根据团队规模和业务成熟度，可以将 LLM 数据工程团队大致分为三类，每类对应不同的推荐架构方案。

### 3.4.1 初创轻量栈：快速验证，拒绝过度设计

**适用场景**：1-5 人数据团队，处于 Proof-of-Concept 或天使轮至 Pre-A 轮阶段，主要任务是快速验证数据配方假说，证明模型具备核心能力。

在这个阶段，最大的工程陷阱是**过度设计**：花三个月搭一套"工业级"的分布式数据平台，等到平台搭完，团队可能已经在对的方向上落后了两个月。初创团队的正确策略是：以最低成本验证核心假说，等到需要处理的数据量真正触碰到单机极限时，再逐步引入分布式能力。

推荐的轻量栈技术组合为：存储层使用 **S3 / MinIO + Parquet**（暂不引入 Iceberg，手动管理版本目录即可）；计算层使用 **DuckDB**（适合单机或小规模数据探查，SQL 语法友好，无需配置集群）和 Python pandas/polars；版本控制使用 **DVC**；管道编排使用 **Prefect** 或 **Dagster**。这套组合的工程搭建时间取决于团队经验、权限流程和数据源复杂度。

值得特别说明的是，DuckDB 在初创团队中常常被低估。它可以直接读写 S3 上的 Parquet 文件，无需将数据下载到本地，同时支持标准 SQL 语法，让不熟悉 PySpark 的工程师快速上手。实际耗时与费用取决于区域、实例折扣、数据格式、压缩方式和查询复杂度，生产使用前应在目标数据样本上做压测。



### 3.4.2 中型团队的平台化建设

**适用场景**：6-20 人数据/算法团队，A 轮至 B 轮阶段，已经验证了核心方向，开始进行百亿 Token 量级的预训练，同时维护数个垂直领域的 SFT 数据管线。

这个阶段面临的核心挑战是数据管线的**标准化与复用**：多个工程师各自开发的清洗脚本缺乏统一接口，无法复用；数据版本管理混乱，不同的实验用了哪个版本的数据无法准确追踪；随着数据量增长，单机处理已无法满足时效性要求。

推荐的中型团队技术栈为：计算层升级为 **Ray Data**（支持多机分布式，Python 原生友好）或 **Spark on EMR**（如果团队有 Spark 经验）；存储层引入 **Apache Iceberg + S3** 实现数据版本管理；引入 **Weights & Biases** 或 **MLflow** 进行实验追踪；数据质量监控基于本章 §2.2 描述的评分卡体系，搭建基础的 Grafana 看板。数据处理代码以算子（Operator）为单位进行模块化封装，形成可复用的算子库。

### 3.4.3 大型组织的多租户协同模式

**适用场景**：20人以上的数据工程团队，B 轮之后或已有大型 AI 业务的科技公司，同时支持多个不同的大模型项目（如通用基座、垂直行业定制、多模态专项等），需要数据基础设施在多项目之间共享资源的同时，保持项目间的数据隔离和权限管控。

大型团队架构的核心挑战是**多租户管理**：如何让不同业务线的 LLM 项目共用底层数据处理集群，同时保证项目A的低质量数据不会污染项目B的数据管线？如何在数十个并行的数据处理任务中进行合理的计算资源调度和优先级分配？

推荐的大型团队方案以**统一数据平台**为核心：底层采用 Kubernetes（K8s）管理 CPU 和 GPU 资源，Ray on Kubernetes 或 Spark on Kubernetes 提供计算调度。隔离强度应按风险选择：高风险项目优先使用独立账号、独立 Bucket 和独立密钥；同一信任域内可使用 S3 Access Point、Bucket/Prefix Policy、KMS 密钥与网络边界组合，但 Prefix 隔离本身不等于强多租户隔离。元数据管理可引入 Apache Atlas 或 AWS Glue Data Catalog，平台团队维护版本化的数据处理算子库。

本书建议按能力成熟度分阶段建设，而不把公开数据集项目的处理流程等同于组织平台建设周期。第一阶段优先打通存储接入、基础清洗、版本管理和最小审计链路；第二阶段补充质量看板、实验追踪和告警；第三阶段再根据租户数量、风险等级和资源争用情况引入更复杂的隔离、血缘洞察和配额管理。表3-3中的周期仅是规划示例，应由团队规模、审批流程、既有平台和验收范围重新估算。

表3-3汇总了相应的对比和工程要点。

*表3-3：三类团队数据栈选型矩阵*

| 团队规模 | 建议存储方案 | 建议计算框架 | 建议编排工具 | 建议版本管理 | 预计搭建周期 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1-5 人（初创） | S3/MinIO + Parquet | DuckDB / Polars | Prefect / Dagster | DVC | 1-2 周 |
| 6-20 人（中型） | S3 + Apache Iceberg | Ray Data 或 Spark | Airflow / Dagster | DVC + MLflow | 1-2 月 |
| 20+ 人（大型） | S3 + Iceberg（多 Bucket 隔离） | Ray on K8s / Spark on K8s | Airflow + Argo | DVC + Glue Catalog + Atlas | 3-6 月 |

---

## 3.5 平台接口与后续章节承接

本章构建的 AI 原生数据栈，不是一个孤立存在的技术选项菜单，而是整本书后续所有工程化内容得以落地的**共同基础设施底座**。理解这一点，有助于读者在后续章节中，当遇到具体的技术实现细节时，能够快速将其定位到本章建立的架构蓝图中对应的层级。

**第二篇（文本预训练数据工程）**中的 MinHash 大规模去重和 KenLM (Heafield 2011) 困惑度过滤主要见第5章，分词、序列化与 DataLoader I/O 优化见第6章。这些能力可运行在本章§3.2.2描述的处理编排层之上，并依赖§3.2.1的接入元数据提供血缘。

**第三篇（多模态数据工程）**中的图文对清洗和视频切片可能使用 GPU 模型，其调度属于本章§3.2.2的处理编排层；具体是否采用 Ray Data，应由算子和基础设施压测决定。

**第七篇（RAG 应用数据工程）**中知识库的实时更新管线，依赖本章§3.2.3 中向量数据库选型（Milvus/Qdrant）的方案来承载向量索引，同时依赖本章§3.2.5 的合规审计能力确保进入知识库的文档不存在版权风险。

**第八篇（数据运营与平台建设）**在本章五层架构的基础上，进一步讨论数据管线可观测性、数据运营、平台化协作和自动化治理。质量评分卡与持续集成/持续交付（continuous integration/continuous delivery，CI/CD）的衔接应以第2章§2.4及第八篇的具体实现为准。

关于能力边界的核心原则：**凡是多个项目或多个数据阶段共同需要的能力，应当平台化**（如去重算子库、质量评分卡框架、数据版本管理）；**凡是与特定业务场景高度定制的能力，应当项目化**（如某个垂直领域的实体识别规则、某个特定数据源的解析逻辑）。平台化的边界不是越大越好。过度抽象会降低具体项目的迭代效率，使项目团队被迫适应平台接口，而不是让平台服务于实际需求。

---

## 本章小结

本章给出了面向大模型数据工程的五层数据栈：采集接入层建立来源、许可和版本记录；处理编排层按算子画像调度 CPU、GPU、内存、网络与 I/O；存储索引层分别管理批量语料、向量索引和实验产物；评测运营层连接质量指标与运行监控；治理安全层提供权限、血缘、审计和撤回能力。

成本治理不能只统计 GPU 租赁或数据处理费用。预算应覆盖数据获取、处理、标注、评测、训练或重训、存储、推理调用、人员和合规等增量成本，并通过可归因的收益、置信区间和盈亏平衡分析支持决策。训练 I/O 是影响算力利用率的成本驱动，应与数据管线共同压测。

轻量栈、平台化栈和多租户平台对应不同的团队规模与风险边界。工具表和建设周期仅提供比较维度，不构成固定选型结论；最终方案应由代表性工作负载、隔离要求、现有能力和验收指标共同确定。

## 参考文献

Zaharia M, Xin R S, Wendell P, Das T, Armbrust M, Dave A, Meng X, Rosen J, Venkataraman S, Franklin M J, Ghodsi A, Gonzalez J, Shenker S, Stoica I (2016) Apache Spark: A Unified Engine for Big Data Processing. Communications of the ACM 59(11):56-65.

Moritz P, Nishihara R, Wang S, Tumanov A, Liaw R, Liang E, Elibol M, Yang Z, Paul W, Jordan M I, Stoica I (2018) Ray: A Distributed Framework for Emerging AI Applications. In: Proceedings of the 13th USENIX Symposium on Operating Systems Design and Implementation, pp 561-577.

Broder A Z (1997) On the Resemblance and Containment of Documents. In: Proceedings of the Compression and Complexity of Sequences, pp 21-29. https://doi.org/10.1109/sequen.1997.666900.

Heafield K (2011) KenLM: Faster and Smaller Language Model Queries. In: Proceedings of the Sixth Workshop on Statistical Machine Translation, pp 187-197.

Robertson S, Zaragoza H (2009) The Probabilistic Relevance Framework: BM25 and Beyond. Foundations and Trends in Information Retrieval 3(4):333-389.

Malkov Y A, Yashunin D A (2020) Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs (HNSW). IEEE Transactions on Pattern Analysis and Machine Intelligence 42(4):824-836. https://doi.org/10.1109/tpami.2018.2889473.

Apache Software Foundation (2024) Apache Iceberg: Table Specification and Documentation. <https://iceberg.apache.org/spec/> (accessed 2024-11).

DVC Team and Contributors (2024) DVC: Data Version Control - Git for Data & Models. Documentation: <https://dvc.org/doc>. Source repository: <https://github.com/iterative/dvc>.

Penedo G, Kydlíček H, Ben Allal L, Lozhkov A, Mitchell M, Raffel C, von Werra L, Wolf T (2024) The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale. arXiv preprint arXiv:2406.17557.

Together Computer (2023) RedPajama: An Open Dataset for Training Large Language Models. GitHub repository. <https://github.com/togethercomputer/RedPajama-Data>.

Sculley D, Holt G, Golovin D, Davydov E, Phillips T, Ebner D, Chaudhary V, Young M, Crespo J F, Dennison D (2015) Hidden Technical Debt in Machine Learning Systems. Advances in Neural Information Processing Systems 28:2503-2511.

Longpre S, Mahari R, Chen A, Obeng-Marnu N, Sileo D, Brannon W, Muennighoff N, Khazam N, Kabbara J, Perisetla K, Wu X, Shippole E, Bollacker K, Wu T, Villa L, Pentland S, Hooker S (2024) The Data Provenance Initiative: A Large Scale Audit of Dataset Licensing & Attribution in AI. Nature Machine Intelligence 6(8):975-987.

Chen D, Huang Y, Pan X, Jiang N, Wang H, Zhang Y, Ge C, Chen Y, Zhang W, Ma Z, Huang J, Lin W, Li Y, Ding B, Zhou J (2025) Data-Juicer 2.0: Cloud-Scale Adaptive Data Processing for and with Foundation Models. arXiv preprint arXiv:2501.14755.
