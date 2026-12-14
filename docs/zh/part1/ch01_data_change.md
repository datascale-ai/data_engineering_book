# 第1章：大语言模型时代的数据革命

<div class="chapter-authors">於俊；陈长汶；王柯</div>

## 摘要

本章说明大模型研发为何从以模型结构为中心，转向由数据、算力和基础设施共同约束的系统工程。章节首先通过一个匿名化复合案例说明，低质量语料、重复样本和基准污染会被误判为优化器、并行训练或模型结构问题，并在训练、评测和业务指标之间形成脱钩。随后，本章回顾 Scaling Laws、Chinchilla 法则、Phi 系列和合成数据实践所揭示的规律：数据规模、数据质量和数据多样性共同决定模型能力边界，且三者之间存在成本与工程约束。最后，本章给出大模型数据工程中的跨职能协作机制、数据飞轮和全书十四篇结构，为后续质量评估、基础设施、预训练数据、多模态数据、对齐数据、RAG、DataOps 和合规治理章节建立统一坐标。

## 关键词

大模型数据工程；Scaling Laws；数据质量；数据飞轮；基准污染；数据基础设施；模型训练生命周期

## 本章内容

- 大模型研发从模型中心转向数据与系统协同治理的主要原因。
- 训练指标、评测指标和业务指标之间的常见脱钩方式。
- 数据规模、质量和多样性之间的工程权衡。
- 大模型数据工程中的关键角色、协作接口和全书结构。

## 1.1 问题背景：训练项目为何受制于数据质量

本节以一个匿名化复合案例说明大模型训练中的数据质量风险。该案例综合了公开技术报告、社区复盘和工业项目中反复出现的共性问题，用于呈现低质量数据如何在训练、评测和上线阶段逐层放大。

### 1.1.1 匿名化复合案例：算力投入未能转化为有效能力
以下为匿名化复合场景，用于说明数据质量问题的工程排查路径；其中参数规模、算力配置和故障现象综合了一线项目中常见模式，不对应任何具体公开事件。某 AI 创业公司数据团队在完成融资后，花费三个月时间，利用数百台服务器组成的分布式爬虫集群，从公网爬取并集成了近 50TB 的中文网页语料、1TB 的 GitHub 开源代码以及 500GB 的 Reddit 讨论数据。团队随后启动千卡 A100 集群，利用 Megatron-LM 框架预训练一个约 70B 参数量级的基座模型。整个算法和工程团队在基础设施搭建（如远程直接内存访问，Remote Direct Memory Access，RDMA 网络调优）、并行训练策略（3D 混合并行架构）和算力节点容错调度上，投入了大量精力。

然而，训练运行约两周后，监控面板开始出现异常。在 Loss（交叉熵损失）曲线接近阶段性平台期时，下降趋势明显放缓，并伴随小幅震荡。在研发团队进行早期的 Checkpoint 评估（Interactive Evaluation）时，模型输出也出现了多类质量问题：

1. **垃圾内容注入**：当给定的 Prompt 是关于“如何保养汽车”时，模型顺畅地生成了前两句专业说明，随即话锋一转，输出了一段与主题毫无关联的低质搜索引擎优化（Search Engine Optimization，SEO）推广文案——这是训练语料中混入大量商业引流页面所留下的“记忆残留”。
2. **重复生成**：当模型生成 Python 代码时，在写完第一个 `def` 函数后，开始大量重复 `\n\n\n\n\n` 或 `return return return`，直至达到最大序列长度。
3. **强背诵弱推理**：给模型输入一道简单的鸡兔同笼变形题，它却逐字复现了某年 GMAT 考试的长篇阅读原题及其版权声明，而面对简单的 3 位数加法仍频繁出错。

在紧急叫停训练的复盘会议上，团队分歧严重。算法工程师怀疑是学习率预热（Warmup）步数不够或 AdamW 优化器参数设置不当；分布式计算工程师怀疑是少量异常设备导致通信梯度同步出现 NaN 并污染全局权重；数据工程师则在抽检最近一次输入批次后发现，低质 SEO 页面、重复模板代码和公开题库内容在训练样本中占比异常。这个结论改变了排障方向：问题不只是模型如何训练，而是训练数据是否具备可学习的信号。

这类问题并非单一团队的偶发事故。在 2023 年以来的大模型训练实践中，语料重复、网页噪声、评测集污染和数据血缘缺失，都被反复证明会显著影响模型能力和训练成本。

### 1.1.2 表现：数据问题如何被误判为模型问题
在传统后端软件开发中，系统崩溃通常伴随着明确的堆栈报错（Stack Trace），指向引发 Bug 的确切代码行。但在以神经网络黑盒为主的数据驱动范式中，**数据质量缺陷往往会表现为模型架构或优化器问题**，从而增加排障难度。

工程排查中，以下三类症状较易相互混淆：

1. **梯度爆炸/消失 vs. 数据严重异常**
    * **排查误区**：当监控看板探测到 Loss 剧烈抖动、或者梯度范数（Gradient Norm）瞬间飙升发散为 NaN 时，算法人员通常的第一反应是调整学习率（Learning Rate）或将梯度裁剪（Gradient Clipping）的阈值调严。
    * **并行排查项**：清洗不充分可能引入未移除的超文本标记语言（HyperText Markup Language，HTML）/可扩展标记语言（eXtensible Markup Language，XML）标签树、极长 base64 编码或控制字符，造成序列异常、吞吐下降、损失尖峰或质量退化。但罕见 Token 本身不会直接导致注意力指数溢出；出现 NaN 时，应同时核查数据长度与掩码、激活和权重尺度、混合精度、优化器状态及内核实现，并通过批次隔离实验确认数据相关性。

2. **生成退化（“复读机”） vs. 注意力崩塌**
    * **排查误区**：当模型生成陷入死循环或反复输出相同字词时，算法层面可能会归结为推理阶段温度参数（Temperature）设置过低，或者是惩罚因子（Repetition Penalty）失效，进而怀疑是多头注意力机制（Multi-Head Attention）坍缩并集中在了某几个固定的 Query-Key 映射上。
    * **并行排查项**：**训练集未充分去重（Deduplication）**是需要优先排查的因素之一。互联网上的大量模板代码、导航栏文本和转载 SEO 文章会提高低价值模式的训练权重，但重复生成也可能受解码参数、上下文模式、训练稳定性和对齐数据影响。工程上应结合数据消融、不同解码设置和 checkpoint 对比定位原因。

3. **“幻觉（Hallucination）”严重 vs. 世界知识构建失败**
    * **排查误区**：对于模型在特定实体领域内生成的事实性错误或虚构内容，部分团队将其完全归因于模型结构，并试图在预训练结束后仅依靠增加领域 SFT 数据或外接 RAG (Lewis et al. 2020) 系统进行修正。
    * **并行排查项**：低信噪比、事实错误或内部矛盾的语料可能增加模型学习错误相关性的风险，但幻觉还受知识覆盖、训练目标、解码方式、检索上下文和评测定义影响。应分别审计预训练与对齐数据、检索链路和生成设置；少量微调不能保证纠正预训练中反复出现的错误模式。

### 1.1.3 训练指标、评测指标与业务目标为何背离
如果进一步分析这个失败案例，会发现一个更值得注意的现象：在大规模训练的早期监控中，Validation Loss 可能随训练步数平滑下降；模型在部分评估平台上的得分也可能较高，但在真实业务的人工盲测中表现明显不足。
这种指标脱钩说明，数据工程缺陷可能同时影响训练监控、离线评测和业务评估之间的对应关系。

*   **训练指标（Loss）的解释风险**：在缺乏正确数据分离机制的情况下，如果用于计算 Validation Loss 的保留测试语料与训练语料来自同一个未经去重和去污染的池子，那么会导致严重的**数据分布同质性重叠**。模型在测试集上的低 Loss 不一定意味着它掌握了泛化推理能力，也可能只是记忆了训练集和验证集共同包含的低质量数据或高频重复样本。
*   **基准测试污染（Benchmark Contamination）**：这是预训练工程中隐蔽且影响严重的数据质量问题之一。团队可能在公开基准测试（如小学数学推理评测集 Grade School Math 8K，GSM8K (Cobbe et al. 2021)，以及大规模多任务语言理解评测集 Massive Multitask Language Understanding，MMLU (Hendrycks et al. 2021)）上取得较高分数，但在真实业务场景的人工盲测中表现平平。事后的数据溯源审计往往指向同一根因：爬虫管线曾不加区分地抓取包含公开评测题库及其解答的代码仓库或网页，由于缺乏 N-gram 级别的去污染检测，相关题目混入了预训练语料。此时模型展示的并非真正的推理泛化能力，而是对已见题目的记忆匹配；一旦遇到分布之外的新问题，能力差距就会暴露。

这次事故的教训不仅体现在算力账单上，也体现在产品节奏、团队信任和后续数据治理成本上。它说明了一个基本事实：当主流模型结构、并行训练框架和推理服务栈逐渐趋同时，数据来源、数据清洗、数据配比和数据质量验证会成为模型能力差异的重要来源。


## 1.2 从模型中心到数据中心的范式迁移

回顾前深度学习时代，在古典机器学习（如推荐系统或早期 CV 任务）中，“特征工程 + 结构各异的复杂算法（SVM、决策树组、胶囊网络等）”曾是主要路径。在 2012 年至 2020 年的深度学习快速发展阶段，研究者持续通过模型结构创新推动任务性能提升，从 AlexNet (Krizhevsky et al. 2012)、ResNet (He et al. 2016) 到 Transformer 及其变体 (Vaswani et al. 2017)，均体现了这一方向。
然而，GPT-3 (Brown et al. 2020) 等大规模自回归语言模型（Autoregressive LM）的出现，使研究和工程投入进一步集中到规模化训练、数据组织和训练配方上。“数据中心主义（Data-centric AI）”并不是否定模型结构创新，而是强调：在相近模型架构下，数据规模、数据质量和数据混合策略对能力表现具有决定性影响。

### 1.2.1 定量规律：Scaling Laws 的起源与 Chinchilla 对数据配比的重塑
如何理解大语言模型能力随规模增长的规律？《Scaling Laws for Neural Language Models》(Kaplan et al. 2020) 研究了交叉熵损失与模型参数量、数据量和计算量之间的经验幂律。Chinchilla 工作 (Hoffmann et al. 2022) 进一步在计算最优设定下拟合了参数量 $N$ 与训练 Token 数 $D$ 对损失的共同影响。其一种表述为：

$$
L(N,D)=E+\frac{A}{N^{\alpha}}+\frac{B}{D^{\beta}}
$$

其中 $E$ 表示不可约损失项，$A$、$B$、$\alpha$、$\beta$ 为经验拟合参数。训练计算量不是与 $N$、$D$ 并列相加的第三个独立损失项，而是约束条件；对稠密 Transformer，可用 $\operatorname{FLOPs}(N,D)\approx kND=C$ 表示其量级关系，常数 $k$ 取决于计算口径与实现。工程上应在给定预算 $C$ 下联合选择 $N$ 与 $D$，而不能重复计入计算量。

**Chinchilla 法则：对数据规模渴求的重估**
然而，在 Scaling Laws 发布初期，行业中存在一个重要认知偏差。许多团队优先追求扩大参数量（例如发布千亿甚至万亿参数规模的大模型，如早期 175B 参数的 GPT-3 (Brown et al. 2020) 以及后续追随者），并倾向于把模型规模直接等同于性能。
但到了 2022 年，DeepMind 的一篇名为《Training Compute-Optimal Large Language Models》（即著名的 Chinchilla 论文）(Hoffmann et al. 2022) 的研究打破了这一幻觉。

DeepMind 研究团队进行了严格控制变量的计算最优（Compute-Optimal）实验。结果显示：参数量为 70B（700 亿）的 Chinchilla 模型，在使用约 1.4T（1.4 万亿）Tokens 训练数据后，多项评测结果超过了此前参数量更大的 280B Gopher 模型 (Rae et al. 2021)。

表1-1汇总了相应的对比和工程要点。

*表1-1：Gopher 与 Chinchilla 数据资源对比。来源：本书整理，数据取自 Hoffmann et al. (2022) 与 Rae et al. (2021)。*

| 模型代号（发布方） | 参数量 $N$ | 投入训练数据的 Token 数 $D$ | 训练算力消耗占比估计 | 推理侧表现特征 |
| :--- | :--- | :--- | :--- | :--- |
| **Gopher** (Rae et al. 2021) | 280B | 300B Tokens（约 0.3T）| 两者训练计算预算量级相近 | 参数量较大，推理部署成本更高 |
| **Chinchilla** (Hoffmann et al. 2022) | **70B** | **1.4T Tokens** | 两者训练计算预算量级相近 | 参数量较小，在多项综合评测中取得更优结果 |

Chinchilla 法则指出：过去行业内的许多模型处于**训练不足（Under-trained）**状态。若想获取计算预算下的最大收益，模型参数量和训练数据所需的 Token 数，应当以大致相同的比例同步增加。一个常用经验口径是：
> **在 Chinchilla 论文的模型族、训练设置和拟合区间内，计算最优点约为每个参数配套 20 个训练 Token；该比例是经验量级，不是跨模型、跨数据质量条件的通用定律。**

例如，若仅按这一经验量级估算，7B 模型对应约 140B 个训练 Token；这不是对语料质量或最终配方的保证。若追求更高的小模型性能，例如 Llama 3 8B，其训练数据规模约为 15T Tokens (Grattafiori et al. 2024)，远超上述粗略计算最优点。这类在训练侧投入更多 Token、以降低固定能力目标下推理成本的策略，仍需结合数据质量、学习率计划和总拥有成本实测。

### 1.2.2 高质量数据与合成数据：Phi 系列的启示
在规模扩张之外，微软研究院的 Phi 系列工作提供了另一条重要路径：通过高度筛选和合成的高质量数据，提升小参数模型在特定任务上的能力表现。

微软发布的 Phi-1 模型参数量仅为 1.3B，训练数据规模约为 7B Tokens。尽管规模远小于许多开源代码模型，Phi-1 在 HumanEval (Chen et al. 2021) 等代码评测上取得了具有竞争力的结果。

Phi-1 的核心方法来自《Textbooks Are All You Need》(Gunasekar et al. 2023)：研究团队先从约 6B 个网页筛选代码 Token 中选择高质量、解释性较强的代码样本，再加入约 1B 个由 GPT-3.5 生成的合成代码材料和练习 Token。该论文没有把 GPT-4 列为这部分数据的生成模型。

当训练数据具有更高信息密度、更少噪声和更清晰的任务结构时，小模型也可能在特定能力上获得显著提升。这说明，合成数据（Synthetic Data）和专家知识蒸馏不是规模扩张的替代品，但可以成为提高数据效率和降低训练成本的重要手段。

### 1.2.3 核心基石：规模、质量与多样性的工程权衡
从上述研究脉络可以看到，在大模型数据工程范式下，真正制约模型能力边界的不是单一维度，而是**规模（Scale）、质量（Quality）与多样性（Diversity）**之间的组合权衡。三者在有限预算和有限时间内很难同时达到最优，每一项的极端化通常会带来另外两项或工程成本上的代价。

表1-2汇总了相应的对比和工程要点。

*表1-2：规模、质量与多样性的成本约束矩阵。来源：本书整理。*

| 核心维度 | 主要数据处理手段 | 直接收益 | 主要约束 |
| :--- | :--- | :--- | :--- |
| **规模 (Scale)** | 依托 Common Crawl、自建爬虫、代码仓库镜像和授权语料库进行大规模采集，并使用 MinHash 局部敏感哈希（Locality-Sensitive Hashing，LSH）、语言识别和基础质量过滤完成第一轮筛选。 | 提供广泛世界知识和多领域语言模式，是模型进入 Scaling Laws 有效区间的必要条件。 | 存储、网络和预处理成本快速上升；如果规模扩张缺少质量闸门，低价值 Token 会直接转化为训练算力浪费。 |
| **质量 (Quality)** | 使用规则过滤、困惑度（Perplexity，PPL）打分、质量分类器、事实核验、专家标注和合成数据审计等机制提升信噪比。 | 降低生成退化、事实错误和格式混乱的风险，在代码、数学、专业问答等高精度任务中尤为关键。 | 高质量数据稀缺，自动评估和人工审计成本高；过度清洗还可能削弱覆盖度和模型泛化。 |
| **多样性 (Diversity)**| 通过语种、领域、模态、任务类型和难度层级的混合配比，构建可持续迭代的数据混合策略（Data Mixing Schedule）。 | 改善领域和语种覆盖，降低单一分布偏置，提高模型在长尾场景、多语言场景和新任务上的适应能力。 | 多样性要求更复杂的解析器、采样策略、数据版本管理和跨团队协调，容易增加平台复杂度。 |

在固定预算、训练目标和上线时限下，规模、质量和多样性通常需要权衡；这并不意味着三者在理论上不能同时提高。成熟的数据设计不是简单扩大语料，而是在三个变量及其成本之间找到可解释、可复现、可迭代的平衡点。

### 1.2.4 传统 AI 生命周期链路与 LLM 数据管线的主要差异
对于长期从事推荐系统、搜索排序或工业视觉任务的工程团队来说，转向大语言模型训练时常会遇到方法论迁移困难。传统数据仓库和机器学习流水线主要处理结构化表格、日志特征和有限标签空间，而大模型训练面对的是非结构化文本、代码、文档、多模态长序列和开放式生成目标。因此，许多抽取、转换与加载（Extract, Transform, Load，ETL）经验仍然有价值，但不能直接替代面向 LLM 的数据清洗、去重、污染检测、配比、版本管理和训练输入/输出（Input/Output，I/O）优化。

表1-3汇总了相应的对比和工程要点。

*表1-3：传统机器学习数据链路与 LLM 原生数据体系对照。来源：本书整理。*

| 对比维度 | 传统机器学习数据流水线（以推荐系统为例） | 大语言模型原生数据体系 |
| :--- | :--- | :--- |
| **核心数据类型载体** | 以用户行为表、业务事件表、传感器日志和特征宽表为主，结构较稳定。 | 以网页文本、代码、论文、PDF、图文对、音视频和交互日志为主，格式多样且边界不稳定。 |
| **数据组织与访问模式** | 规模可从 GB 到 PB；常按稳定 Schema、事件时间和特征键进行批流处理与点查。 | 规模同样可从 GB 到 PB；更强调长文本/多模态解析、Token 化、顺序读取、去污染和训练输入可复现性。 |
| **质量风控博弈点** | 关注缺失值、异常值、标签错误、类别不平衡和特征泄漏。 | 关注文本重复、网页噪声、基准污染、版权与个人身份识别信息（Personally Identifiable Information，PII）、领域偏置、时效衰败和跨模态错位。 |

从上述对比可以看到，LLM 数据工程的关键挑战并不是把传统数据平台扩大一两个数量级，而是重新定义数据的生产目标、质量指标和训练接口。在很多一线团队中，研究人员和工程人员的大量工作已经转向数据配方、清洗规则、评测集隔离、合成数据审计和训练吞吐优化。数据工程由此从辅助环节变为模型研发的核心能力。


## 1.3 LLM 项目中的角色重组与协作接口

由于数据在整个训练链路中的战略地位升格，原有的组织架构面临重估。传统的“数据部门搞数据仓库，算法部门搞模型训练，工程部门搞上线”的线性流水线模式，已经无法适应大模型迭代的节奏。

### 1.3.1 全新协作：从数据接力到"数据飞轮"

在 LLM 研发体系中，算法、数据、基础设施和评测角色之间的协作边界需要重新定义。数据不再沿单向流水线交付，而是在训练结果、评测反馈和数据治理动作之间形成可追溯的**数据飞轮（Data Flywheel）**。

所谓数据飞轮，指的是一个持续自我强化的数据闭环：模型上线后，前端用户的交互行为（如对回答的赞/踩、修改建议、放弃率等）会被采集记录；这些在线负反馈数据经过数据工程师的清洗、标注和结构化处理，转化为下一轮基于人类反馈的强化学习（Reinforcement Learning from Human Feedback，RLHF）(Ouyang et al. 2022) 的偏好对比集；新的偏好数据进入对齐阶段训练出更好的模型；更好的模型再次部署，产生更高质量的在线反馈数据。

图1-1展示了相应的流程或结构。

![图1-1：大模型时代数据工程职责重构图，展示平台、数据、算法、标注、产品与合规角色之间的闭环接口](../../images/part1/Yu-Chap01-Fig01.svg)

*图1-1：大模型时代数据工程职责重构图，展示平台、数据、算法、标注、产品与合规角色之间的闭环接口。来源：本书自绘；Alt text：数据飞轮中的平台、数据、算法、标注、产品与合规六类角色及其闭环接口。*

这个飞轮得以高速运转的前提，是每个角色之间存在**清晰、可执行的数据交接服务级别协议（Service Level Agreement，SLA）**。否则，一旦某个接口模糊（例如"产品侧说反馈数据给数据团队，但格式和字段没有约定"），飞轮就会在最脆弱的环节停滞。表 1-4 将这种协作关系展开为六类常见角色、上下游接口和可验收交付物，便于团队在立项阶段形成统一责任边界。

*表1-4：LLM 项目核心角色与数据接口职责。来源：本书整理。*

| 角色 | 核心数据职责 | 向上游索取的数据 | 向下游交付的数据 | 关键 SLA 指标 |
| :--- | :--- | :--- | :--- | :--- |
| **平台架构师 / 机器学习工程运维（Machine Learning Operations，MLOps）** | 建设并运维底层算力调度、分布式文件系统（如 Lustre / Hadoop 分布式文件系统，Hadoop Distributed File System，HDFS）、训练集群稳定性 | 数据工程师提交的数据包路径、格式规范、大小预估 | 稳定的 GPU/TPU 训练集群访问接口、DataLoader 优化建议 | 以项目基线定义训练稳定性、I/O 等待时间和 GPU 利用率目标 |
| **大模型数据工程师** | 原始语料采集（爬虫/应用程序编程接口，Application Programming Interface，API）、多阶段清洗（去重、去噪、脱敏）、数据配比与混合采样、数据版本管理 | 算法团队的领域权重配比需求、安全合规的黑名单规则、标注团队的 SFT 样本反馈 | 通过质量评分卡验收的 Parquet/JSONL 格式数据包；数据血缘文档 | 每批数据需提供质量评分、抽检记录、血缘记录和交付时间承诺 |
| **算法 / 预训练研究员** | 设计 Tokenizer 词表、制定训练数据配比策略（Data Mixture Recipe）、关注 Loss 曲线与 Eval 基准变化 | 清洗后的标准化数据包；数据集统计报告（领域分布、去重率、PPL 分布） | 数据配比权重需求文档；新增的 Eval 套件定义；消融实验结论（某类数据对哪个基准有多大提升） | 消融实验周期和数据增量需求应写入项目排期，而不是口头约定 |
| **AI 标注 / 提示词专家** | 设计符合人类偏好的 SFT 样本指令集、制定 RLHF 打分规范、精编 RAG 知识库问答（Question Answering，QA）样本 | 数据工程师提供的原始文本供筛选；算法团队的模型弱点报告（哪类指令失效） | 高质量的（Prompt, Response）对；偏好打分集（chosen/rejected）；RAG 标准评测集 | 标注吞吐、专家复核率和一致性指标需由任务难度与领域风险共同确定 |
| **模型产品 / 应用层** | 收集线上真实用户反馈、定义业务场景覆盖需求、提供线上异常监控代理指标 | 算法团队提供的模型 API 及性能报告；数据团队提供的覆盖度分析 | 线上负样本（用户负反馈、修改后的回答）；新场景的数据需求规格书；线上幻觉异常 case 汇总报告 | 线上异常汇总和新场景需求应形成固定节奏的书面交付物 |
| **安全与合规专员** | 源语料版权溯源审计、PII 个人隐私数据监控、毒性内容与偏见评估拦截 | 所有即将入库语料的来源元信息（URL、抓取时间戳、许可证类型）；SFT 样本的最终版本 | 版权合规评估报告；PII 过滤规则集更新；毒性/偏见评估分数；合规通过的 Green-light 证明 | 高风险来源、敏感数据和公开发布数据需设置独立审查与阻断机制 |

**数据飞轮的完整时序：示意案例**

下面的时序用于说明角色接口和交付物关系，数字仅为便于阅读的项目管理口径，不代表公开项目的实测收益。真实项目必须以预注册的评测集、灰度分流和统计检验报告为准。

代码清单1-1给出了一个最小可行数据飞轮周期的时序示例，展示反馈、数据清洗、合规审查、偏好训练和灰度发布如何衔接。

```text
[T+0  周] 算法团队在评测中发现模型对长篇法律问答存在系统性幻觉缺陷
              ↓
[T+0  周] 产品团队从线上收集用户对相关 case 的踩踏和修改记录（形成一批负反馈样本）
              ↓
[T+1  周] 数据工程师接收负反馈数据，清洗成标准 JSONL 格式，分类整理为"事实性错误"和"格式问题"
              ↓
[T+1  周] 标注专家挑选高置信事实性错误 case，并为每条写出质量更高的 chosen 答案
              ↓
[T+2  周] 安全合规审查新增 SFT 数据（无版权来源风险、无 PII 泄露）→ 通过
              ↓
[T+2  周] 数据工程师将成对的（rejected, chosen）数据打包，追加写入偏好对比数据库
              ↓
[T+3  周] 算法团队使用新增偏好数据进行直接偏好优化（Direct Preference Optimization，DPO）(Rafailov et al. 2023) 微调，并记录训练配置与数据版本
              ↓
[T+4  周] 新模型版本在冻结评测集和人工盲测中达到上线门槛，进入小流量灰度
              ↓
[T+5  周] 产品团队确认关键问题样本复现率下降且无新增高风险回归 → 扩大发布，进入下一轮飞轮
```

*代码清单1-1：最小可行数据飞轮周期的时序示例*

以上就是一个最小可行数据飞轮（MVP Data Flywheel）的完整时序。没有这种级别的角色分工与 SLA 约束，飞轮会在某个环节出现信息失真或时间拖延，最终使模型迭代周期从数周延长到数月。

### 1.3.2 团队能力模型与岗位演进

现代的**大模型数据工程师（LLM Data Engineer）**已经从传统数据工程、机器学习工程和平台工程之间分化出来。这个角色不再只负责 SQL 报表或离线 ETL，也不只是执行标注规范，而是处于模型研发链条的数据接口位置，需要同时具备以下四类能力：

1. **大规模分布式计算能力**：包括使用 Ray Data、Apache Spark、Dask 等并行计算框架设计和调优大规模去重作业，以及区分 I/O 瓶颈与计算瓶颈、调整分区策略（Partitioning）并避免少量超大 Shard 阻塞整体作业。MinHash LSH (Broder 1997) 和 Bloom Filter (Bloom 1970) 是此类作业中的常用技术组件。
2. **算法感知能力（ML-Awareness）**：包括理解 Tokenization 的基本原理（如字节对编码，Byte Pair Encoding，BPE，以及 Unigram LM），分析 Perplexity（困惑度）分布与数据质量之间的关系，并使用 KenLM (Heafield 2011) 等 N-gram 语言模型构造候选数据的质量特征。数据工程师还需要与算法研究人员设计消融实验（Ablation Study），通过受控对照估计特定语料对模型能力和基准结果的贡献。
3. **数据治理与版本控制工程**：像 Git 控制代码版本一样，用 LakeFS 或数据版本控制（Data Version Control，DVC）管理 TB 乃至 PB 级别的数据集版本。每一次数据过滤规则的修改、每一次领域配比权重的调整，都应当形成一个可追溯的数据版本提交（commit）。这是数据工程区别于"数据搬运"的根本体现——当模型训练出问题时，必须能够"git bisect"般地将低质量数据的源头精确定位到某次配比调整或某一批爬取数据。
4. **数据生态研判与工具链整合能力**：包括分析主流开源数据集（如 The Pile (Gao et al. 2020)、RefinedWeb (Penedo et al. 2023)、FineWeb-Edu (Lozhkov et al. 2024)、Dolma (Soldaini et al. 2024)、DCLM-Baseline (Li et al. 2024)）的内容构成与局限，并根据任务特征选择 Data-Juicer (Chen et al. 2024)、datatrove (Penedo et al. 2024)、dolma-toolkit 或通用 ETL 框架，形成可维护的数据处理工具链。

表1-5汇总了相应的对比和工程要点。

*表1-5：LLM 与传统 ML 数据工程师能力边界。来源：本书整理。*

| 能力维度 | 传统 ML 数据工程师 | LLM 数据工程师 |
| :--- | :--- | :--- |
| **核心技术栈** | SQL / Pandas / Spark ETL / BI 报表 | Ray Data / datatrove / MinHash / KenLM / LakeFS |
| **数据体量经验** | GB ~ TB（结构化表格为主） | TB ~ PB（非结构化文本 / 代码 / 图文混排） |
| **质量评判能力** | 判断缺失值、离群点、类别失衡 | 判断文本重复率、PPL 分布异常、基准污染、毒性和偏见 |
| **算法接口深度** | 几乎不需理解模型内部机制 | 需理解 Tokenizer、Attention 计算、Loss 曲线与数据分布的关系 |
| **合规意识** | 了解《通用数据保护条例》（General Data Protection Regulation，GDPR）基础脱敏要求 | 需具备版权法律认知、PII 检测能力（命名实体识别，Named Entity Recognition，NER + 正则）、robots.txt 合规观 |
| **数据版本习惯** | 数据库 Schema 版本 / 定时快照备份 | 数据集 Git 化：LakeFS commit / DVC pipeline 追踪 |

该岗位的能力体系可分为三个层次：基础层覆盖大规模文本清洗、MinHash 去重、PPL 过滤和常用工具链；工程层覆盖 DVC、LakeFS、数据版本和质量评分卡等流水线能力；协同层则要求将数据变更与模型指标、业务反馈及审计记录关联起来，并与算法、标注、产品和合规团队形成稳定接口。这一体系强调的不是单一工具的使用，而是数据系统的可追溯、可复盘和持续迭代能力。

---

## 1.4 全生命周期地图与全书结构

理解上述范式变革后，需要用一个全局地图来定位大模型数据工程的主要问题域。本书以系统工程视角将知识结构组织为十四篇。

图1-2展示了相应的流程或结构。

![图1-2：全书十四篇制生命周期地图，展示从总论、预训练、多模态、对齐、应用、平台、合规到项目实战的知识结构](../../images/part1/Yu-Chap01-Fig02.svg)

*图1-2：全书十四篇制生命周期地图。来源：本书自绘；Alt text：从总论、预训练、多模态、对齐、应用到平台、合规与项目实战的十四篇知识结构。*

该图展示从总论、预训练、多模态、对齐、应用、平台、合规到项目实战的知识结构。

### 1.4.1 十四篇内容与生命周期阶段的对应关系
1. **第一篇（总论与基础设施）**：确立问题意识、质量语言与基础设施坐标。
2. **第二篇（文本预训练数据工程）**：覆盖采集、清洗、去重、分词、序列化和高效加载。
3. **第三篇（多模态数据工程）**：处理图文对、文档 OCR、视频音频和跨模态对齐。
4. **第四至第六篇（对齐、合成与推理数据）**：
    * **第四篇（指令微调与偏好数据）**讨论 SFT、偏好数据、奖励信号和标注 QA。
    * **第五篇（合成数据工程）**讨论如何用强模型、规则验证和数据审计构建可控的合成数据工厂。
    * **第六篇（推理与 Agent 数据工程）**关注思维链（Chain-of-Thought，CoT）、Tool-Use、Agent 记忆和多轮交互数据。
5. **第七篇（应用级数据工程）**：讨论 RAG、多模态检索、在线反馈和知识更新。
6. **第八至第十一篇（系统、资产、Agent 与合规治理）**：
    * **第八篇（DataOps、版本追踪与实验治理）**讨论数据版本、实验追踪、可观测性和质量门禁。
    * **第九篇（数据资产、数据产品与数据契约）**讨论数据目录、元数据治理、数据产品化、契约和内部数据市场。
    * **第十篇（智能化数据工程与 Data Engineering Agent）**讨论数据工程 Agent 如何参与采集、清洗、标注、评测和安全协同。
    * **第十一篇（隐私合规与数据安全）**讨论隐私保护、合规审计、联邦学习和安全边界。
7. **第十二至第十四篇（专项数据集、开源配方与项目案例）**：
    * **第十二篇（专项数据集与数据工程实践）**用具体数据对象验证前文方法。
    * **第十三篇（开源大模型数据工程配方与范式）**抽象预训练、后训练、推理强化学习和多模态模型的数据配方。
    * **第十四篇（项目案例研究）**通过端到端项目展示从数据集设计到工程交付的完整路径。

---

## 1.5 内容组织与后续章节承接

本书后续章节覆盖预训练数据、多模态数据、对齐数据、RAG 应用、平台治理、合规和项目实战。本节说明不同技术职责与各篇内容的对应关系，具体工程细节在相应章节展开。

### 1.5.1 不同技术职责与章节关系

**平台工程 / MLOps。** 第1章至第3章提供基础框架，第二篇讨论分布式清洗与 DataLoader 优化，第八篇和第九篇分别展开 DataOps 平台及数据资产与数据契约。这些内容共同形成吞吐、版本、血缘和可观测性的基础设施视角。

**传统机器学习工程。** 第一篇说明范式差异，第二篇和第四篇分别讨论文本预训练数据以及指令微调与偏好数据。这些内容对应从结构化特征工程向非结构化语义清洗、去重、污染检测和样本设计的能力迁移。

**全栈大模型数据工程。** 第一篇建立基础框架，第二、三篇讨论数据获取与处理，第四至第六篇覆盖对齐与推理数据，第七篇聚焦应用级数据工程，第八至第十一篇讨论平台、资产、Agent 与合规治理，第十二至第十四篇以专项数据集、开源配方和项目案例验证前述方法。该结构覆盖从数据来源、质量评估、平台接口到合规审计的端到端链路。

表1-6汇总了相应的对比和工程要点。

*表1-6：不同技术职责与各篇内容的相关度（1=低，5=高），评分用于内容定位而非实测评价。来源：本书整理；评分为内容组织建议，非实测评价。*

| 篇章 | 平台/MLOps 工程师 | 转型机器学习工程师 | 全栈 LLM Data 专家 |
| :--- | :---: | :---: | :---: |
| 第一篇（本篇）范式与总纲 | 5 | 5 | 5 |
| 第二篇 预训练文本数据 | 5 | 5 | 5 |
| 第三篇 多模态数据 | 3 | 3 | 5 |
| 第四篇 SFT 与偏好数据 | 2 | 4 | 5 |
| 第五篇 合成数据工厂 | 2 | 3 | 5 |
| 第六篇 CoT 与 Agent 数据 | 2 | 3 | 5 |
| 第七篇 RAG 应用级数据栈 | 3 | 5 | 5 |
| 第八篇 DataOps 平台 | 5 | 3 | 5 |
| 第九篇 数据资产与数据契约 | 4 | 3 | 5 |
| 第十篇 数据工程 Agent | 4 | 3 | 5 |
| 第十一篇 隐私与合规 | 4 | 3 | 5 |
| 第十二篇 专项数据集实践 | 3 | 4 | 5 |
| 第十三篇 开源数据配方 | 3 | 4 | 5 |
| 第十四篇 项目实战 | 4 | 4 | 5 |

### 1.5.2 跨职能协作中的常见认识偏差

跨职能协作中常见以下三类认识偏差：

**误区一：只关注模型参数修改，忽视上游数据变化。**
当训练 Loss 发生抖动时，常见反应是调整学习率或优化器参数。但在 LLM 工程中，应首先检查最近一轮是否有新批次数据接入，数据打乱（Shuffle）逻辑是否因分布式节点数量变化而失效，或数据长度打包（Packing）策略是否因某批超长文本混入而打破原有分布。**数据优先于参数**，是 LLM 工程排障的基本原则。

**误区二：轻视数据版本与运营体系，认为数据是"一次写成，永远可用"的静态资产。**
事实上，LLM 的训练数据集是一类持续演进的资产，而不是一次性完成的静态文件。版权和合规要求可能要求团队移除某个来源的语料；新的对抗 Prompt 被公开后，安全对齐数据需要及时更新；业务新增垂直领域需求时，也需要补充专域语料。没有严谨的数据质量评分机制和版本回滚能力，团队很难形成可持续的数据工程体系。

**误区三：将"合成数据"与"低质数据"画等号。**
受早期低质量合成样本的影响，许多工程师容易低估合成数据的价值。然而，现代大模型时代的合成数据，尤其是以强模型带弱模型的知识蒸馏范式，已经不同于简单随机增强。精心设计的 Prompt、强模型生成、规则验证和人工审计相结合，可以产出在逻辑严密性和场景覆盖度上具有较高价值的样本。第五篇将系统讨论合成数据工厂的工程实践。

### 1.5.3 后续章节衔接

第一章明确了大模型数据工程的基本问题、角色接口和全书地图。进入具体工程章节之前，还需要定义全链路共同认可的**工程验收标准**，即贯穿全书的数据质量语言。

第2章建立大模型数据的质量字典，从统一质量语言出发，分析预训练、SFT、RLHF 和 RAG 四个阶段的质量标准，并引入数据发布评分卡（Data Release Scorecard），使质量评估形成可量化、可触发自动拦截的工程闸门。第3章进一步讨论 Ray、Apache Iceberg、S3 / MinIO 对象存储等基础设施如何支撑该治理体系。

只有确立质量共识和底层平台基础，第二篇关于 Common Crawl、网页文本、代码和专业语料的预训练数据工程才有稳定的执行坐标。

---

## 本章小结

本章以匿名化复合案例说明数据质量问题会在训练、评测和业务上线之间持续放大，并结合 Scaling Laws 与 Chinchilla 法则分析数据规模、质量和多样性对模型能力边界的共同影响。传统 AI 数据链路与大模型原生数据体系的对比表明，两者在数据对象、质量目标、处理方式和风险边界上存在显著差异。本章进一步定义六类核心角色、数据交接 SLA、数据飞轮以及不同技术职责与全书内容的对应关系，为后续质量框架、基础设施和具体数据流水线提供统一坐标。

数据工程不是简单的数据搬运，而是影响大模型能力边界、成本结构和风险治理的核心系统。第2章在此基础上建立统一的质量标准与治理语言。

## 参考文献

Kaplan J, McCandlish S, Henighan T, Brown T B, Chess B, Child R, Gray S, Radford A, Wu J, Amodei D (2020) Scaling Laws for Neural Language Models. arXiv preprint arXiv:2001.08361.

Hoffmann J, Borgeaud S, Mensch A, Buchatskaya E, Cai T, Rutherford E, de Las Casas D, Hendricks L A, Welbl J, Clark A, Hennigan T, Noland E, Millican K, van den Driessche G, Damoc B, Guy A, Osindero S, Simonyan K, Elsen E, Rae J W, Vinyals O, Sifre L (2022) Training Compute-Optimal Large Language Models. arXiv preprint arXiv:2203.15556.

Rae J W, Borgeaud S, Cai T, Millican K, Hoffmann J, Song F, Aslanides J, Henderson S, Ring R, Young S, Rutherford E, Hennigan T, Menick J, Cassirer A, Powell R, van den Driessche G, Hendricks L A, Rauh M, Huang P S, Glaese A, Welbl J, Dathathri S, Huang S, Uesato J, Mellor J, Higgins I, Creswell A, McAleese N, Wu A, Elsen E, Jayakumar S, Buchatskaya E, Budden D, Sutherland E, Simonyan K, Paganini M, Sifre L, Martens L, Li X L, Kuncoro A, Nematzadeh A, Gribovskaya E, Donato D, Lazaridou A, Mensch A, Lespiau J B, Tsimpoukelli M, Grigorev N, Fritz D, Sottiaux T, Pajarskas M, Pohlen T, Gong Z, Toyama D, de Masson d'Autume C, Li Y, Terzi T, Mikulik V, Babuschkin I, Clark A, de Las Casas D, Guy A, Jones C, Bradbury J, Johnson M, Hechtman B, Weidinger L, Gabriel I, Isaac W, Lockhart W, Osindero S, Rimell L, Dyer C, Vinyals O, Ayoub K, Stanway J, Bennett L, Hassabis D, Kavukcuoglu K, Irving G (2021) Scaling Language Models: Methods, Analysis & Insights from Training Gopher. arXiv preprint arXiv:2112.11446.

Brown T B, Mann B, Ryder N, Subbiah M, Kaplan J D, Dhariwal P, Neelakantan A, Shyam P, Sastry G, Askell A, Agarwal S, Herbert-Voss A, Krueger G, Henighan T, Child R, Ramesh A, Ziegler D, Wu J, Winter C, Hesse C, Chen M, Sigler E, Litwin M, Gray S, Chess B, Clark J, Berner C, McCandlish S, Radford A, Sutskever I, Amodei D (2020) Language Models are Few-Shot Learners. Advances in Neural Information Processing Systems 33:1877-1901.

Grattafiori A, Dubey A, Jauhri A, Pandey A, Kadian A, Al-Dahle A, Letman A, Mathur A, Schelten A, Vaughan A, Yang A, Fan A, others (2024) The Llama 3 Herd of Models. arXiv preprint arXiv:2407.21783.

Gunasekar S, Zhang Y, Aneja J, Mendes C C T, Del Giorno A, Gopi S, Javaheripi M, Kauffmann P, de Rosa G, Saarikivi O, Salim A, Shah S, Behl H S, Wang X, Bubeck S, Eldan R, Kalai A T, Lee Y T, Li Y (2023) Textbooks Are All You Need. arXiv preprint arXiv:2306.11644.

Li Y, Bubeck S, Eldan R, Del Giorno A, Gunasekar S, Lee Y T (2023) Textbooks Are All You Need II: phi-1.5 technical report. arXiv preprint arXiv:2309.05463.

Gao L, Biderman S, Black S, Golding L, Hoppe T, Foster C, Phang J, He H, Thite A, Nabeshima N, Presser S, Leahy C (2020) The Pile: An 800GB Dataset of Diverse Text for Language Modeling. arXiv preprint arXiv:2101.00027.

Penedo G, Malartic Q, Hesslow D, Cojocaru R, Cappelli A, Alobeidli H, Pannier B, Almazrouei E, Launay J (2023) The RefinedWeb Dataset for Falcon LLM: Outperforming Curated Corpora with Web Data, and Web Data Only. arXiv preprint arXiv:2306.01116.

Lozhkov A, Ben Allal L, von Werra L, Wolf T (2024) FineWeb-Edu: the finest collection of educational content the web has to offer. Hugging Face dataset. <https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu>.

Soldaini L, Kinney R, Bhagia A, Schwenk D, Atkinson D, Authur R, Bogin B, Chandu K, Dumas L, Elazar Y, Hofmann V, Jha A H, Kumar S, Lucy L, Lyu X, Lambert N, Magnusson I, Morrison J, Muennighoff N, Naik A, Nam G, Peters M E, Ravichander A, Richardson L, Shen Z, Strubell E, Subramani N, Tafjord O, Walsh N, Zettlemoyer L, Smith N A, Hajishirzi H, Beltagy I, Groeneveld D, Dodge J, Lo K (2024) Dolma: An Open Corpus of Three Trillion Tokens for Language Model Pretraining Research. arXiv preprint arXiv:2402.00159.

Li J, Fang A, Smyrnis G, Ivgi M, Jordan M, Gadre S, Bansal H, Guha E, Keh S, Arora K, Garg S, Xin R, Muennighoff N, Heckel R, Mercat J, Chen M, others (2024) DataComp-LM: In search of the next generation of training sets for language models. arXiv preprint arXiv:2406.11794.

Heafield K (2011) KenLM: Faster and Smaller Language Model Queries. In: Proceedings of the Sixth Workshop on Statistical Machine Translation, pp 187-197.

Broder A Z (1997) On the Resemblance and Containment of Documents. In: Proceedings of the Compression and Complexity of Sequences, pp 21-29.

Bloom B H (1970) Space/time Trade-offs in Hash Coding with Allowable Errors. Communications of the ACM 13(7):422-426.

Chen D, Huang Y, Ma Z, Chen H, Pan X, Ge C, Gao D, Xie Y, Liu Z, Gao J, Li Y, Ding B, Zhou J (2024) Data-Juicer: A One-Stop Data Processing System for Large Language Models. In: Proceedings of the ACM SIGMOD International Conference on Management of Data, Companion Volume, pp 120-134.

Penedo G, Kydlíček H, Cappelli A, Sasko M, Wolf T (2024) DataTrove: large scale data processing. GitHub repository. <https://github.com/huggingface/datatrove>.

Ouyang L, Wu J, Jiang X, Almeida D, Wainwright C, Mishkin P, Zhang C, Agarwal S, Slama K, Ray A, Schulman J, Hilton J, Kelton F, Miller L, Simens M, Askell A, Welinder P, Christiano P F, Leike J, Lowe R (2022) Training Language Models to Follow Instructions with Human Feedback. Advances in Neural Information Processing Systems 35:27730-27744.

Rafailov R, Sharma A, Mitchell E, Manning C D, Ermon S, Finn C (2023) Direct Preference Optimization: Your Language Model Is Secretly a Reward Model. Advances in Neural Information Processing Systems 36:53728-53741.

Lewis P, Perez E, Piktus A, Petroni F, Karpukhin V, Goyal N, Küttler H, Lewis M, Yih W T, Rocktäschel T, Riedel S, Kiela D (2020) Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. Advances in Neural Information Processing Systems 33:9459-9474.

Vaswani A, Shazeer N, Parmar N, Uszkoreit J, Jones L, Gomez A N, Kaiser L, Polosukhin I (2017) Attention Is All You Need. Advances in Neural Information Processing Systems 30.

Krizhevsky A, Sutskever I, Hinton G E (2012) ImageNet Classification with Deep Convolutional Neural Networks. Advances in Neural Information Processing Systems 25:1097-1105.

He K, Zhang X, Ren S, Sun J (2016) Deep Residual Learning for Image Recognition. In: Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, pp 770-778.

Cobbe K, Kosaraju V, Bavarian M, Chen M, Jun H, Kaiser L, Plappert M, Tworek J, Hilton J, Nakano R, Hesse C, Schulman J (2021) Training Verifiers to Solve Math Word Problems (GSM8K). arXiv preprint arXiv:2110.14168.

Hendrycks D, Burns C, Basart S, Zou A, Mazeika M, Song D, Steinhardt J (2021) Measuring Massive Multitask Language Understanding (MMLU). In: International Conference on Learning Representations.

Chen M, Tworek J, Jun H, Yuan Q, Pinto H P d O, Kaplan J, Edwards H, Burda Y, Joseph N, Brockman G, others (2021) Evaluating Large Language Models Trained on Code (HumanEval). arXiv preprint arXiv:2107.03374.
