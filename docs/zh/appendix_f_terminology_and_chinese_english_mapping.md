# 附录F：术语表与中英文索引

## F.1 使用说明

本附录收录全书反复出现、容易产生歧义或需要固定译法的核心术语。卷前缩写表用于查询缩写的全称，本术语表则用于说明概念的工程含义、适用边界及相近概念之间的区别。具体实现和方法论仍以相应章节为准。

术语采用“中文主称—英文名称—缩写—本书中的含义”四列组织。中文正文首次引入术语时，原则上采用“中文主称（英文全称，缩写）”形式；此后可使用中文主称或已经定义的缩写。

## F.2 核心术语表

表 F-1 给出核心术语的中英文主称、缩写和本书中的使用边界。

*表 F-1：全书核心术语中英文对照与使用边界。来源：本书整理。*

| 中文主称 | 英文名称 | 缩写 | 本书中的含义或使用边界 |
| :-- | :-- | :-- | :-- |
| 基础模型 | Foundation Model | FM | 在大规模数据上训练、能够适配多类下游任务的通用模型 |
| 大语言模型 | Large Language Model | LLM | 以语言建模为核心、能够处理或生成自然语言及相关符号序列的模型 |
| 多模态大模型 | Multimodal Large Language Model | MLLM | 联合处理文本、图像、音频、视频或其他模态的基础模型 |
| 数据工程 | Data Engineering | - | 围绕数据采集、处理、质量、交付、运行和反馈建立的工程体系 |
| 数据治理 | Data Governance | - | 围绕数据权责、标准、权限、质量、合规和生命周期建立的制度与机制 |
| 数据资产 | Data Asset | - | 具有明确来源、版本、责任人、质量状态和使用边界的可治理数据对象 |
| 数据产品 | Data Product | - | 面向稳定使用者和使用场景，以接口、服务或数据集形式持续交付的数据能力 |
| 数据契约 | Data Contract | - | 数据生产方与消费方对 schema、质量、语义、时效和变更方式形成的约定 |
| 数据卡片 | Data Card | - | 披露数据来源、范围、构建过程、预期用途、限制和版本的信息载体 |
| 模型卡片 | Model Card | - | 披露模型用途、评测、限制和风险的信息载体 |
| 数据谱系 | Data Lineage | - | 记录数据来源、处理动作、版本及下游依赖关系的可追溯链路 |
| 数据版本 | Data Version | - | 对可复现的数据状态进行标识的版本单元 |
| 数据快照 | Data Snapshot | - | 在特定时间点冻结的数据状态截面 |
| 版本冻结 | Version Freeze | - | 在评测、发布或复现期间固定数据、配置和代码版本的控制动作 |
| 数据质量 | Data Quality | - | 数据满足既定用途的程度，包括准确性、完整性、一致性、覆盖度和可追溯性 |
| 质量门禁 | Quality Gate | - | 数据进入下一阶段前必须满足的自动或人工检查条件 |
| 数据切片 | Data Slice | - | 按来源、语言、领域、难度、群体或其他条件划分的分析子集 |
| 数据污染 | Data Contamination | - | 训练、验证、测试或任务数据之间发生不应存在的信息泄漏 |
| 去重 | Deduplication | - | 识别并移除完全重复或近似重复样本的过程 |
| 去污染 | Decontamination | - | 识别并隔离训练数据与评测数据等受控集合之间泄漏的过程 |
| 标注一致性 | Annotation Agreement | - | 多名标注者或多轮标注对同一规则的符合程度 |
| 合成数据 | Synthetic Data | - | 由模型、规则、模拟器或程序生成的数据 |
| 指令微调 | Supervised Fine-Tuning | SFT | 使用指令—响应等监督样本对模型进行任务适配的训练阶段 |
| 人类反馈强化学习 | Reinforcement Learning from Human Feedback | RLHF | 使用人类偏好信号训练奖励模型或优化策略的方法族 |
| 直接偏好优化 | Direct Preference Optimization | DPO | 直接利用偏好对优化模型、无需显式训练奖励模型的方法 |
| 检索增强生成 | Retrieval-Augmented Generation | RAG | 在生成过程中检索外部证据并将其纳入上下文的方法 |
| 智能体 | Agent | - | 能够感知状态、规划步骤、调用工具并依据结果继续行动的系统组件 |
| 智能体轨迹 | Agent Trajectory | - | 按时间顺序记录状态、决策、工具调用、结果和反馈的结构化事件链 |
| 工具调用 | Tool Use | - | 模型或智能体通过受控接口调用外部能力的行为 |
| 数据工程智能体 | Data Engineering Agent | - | 面向数据发现、处理、质检、治理、编排或诊断任务的智能体系统 |
| 数据运营 | Data Operations | DataOps | 通过自动化、版本控制、观测和反馈持续运行数据生产流程的方法体系 |
| 可复现性 | Reproducibility | - | 在给定数据、代码、配置和环境条件下重新获得可比较结果的能力 |
| 可观测性 | Observability | - | 通过日志、指标、追踪和样本证据判断系统内部状态的能力 |
| 回写 | Write-back | - | 将评测、运行或人工复核结果写回数据资产或生产流程的动作 |
| 回滚 | Rollback | - | 将数据、配置或服务恢复到先前稳定版本的动作 |
| 审计轨迹 | Audit Trail | - | 支撑责任追溯和过程复核的操作记录 |
| 隐私增强技术 | Privacy-Enhancing Technologies | PETs | 在控制隐私暴露的前提下支持数据使用和协作的一组技术 |
| 差分隐私 | Differential Privacy | DP | 通过随机化机制量化限制单条记录对输出影响的隐私框架 |
| 联邦学习 | Federated Learning | FL | 在不集中各方原始数据的前提下开展联合训练的方法 |
| 安全多方计算 | Secure Multi-Party Computation | MPC | 多方在不披露各自原始输入的前提下协同计算的密码技术 |
| 可信执行环境 | Trusted Execution Environment | TEE | 依赖硬件隔离保护代码和数据机密性、完整性的执行环境 |
| 同态加密 | Homomorphic Encryption | HE | 允许对密文执行特定计算的加密技术 |
| 数据保护影响评估 | Data Protection Impact Assessment | DPIA | 对个人数据处理活动的必要性、风险和缓解措施进行系统评估的过程 |

## F.3 易混淆术语辨析

### F.3.1 数据集、数据资产与数据产品

“数据集”强调样本集合；“数据资产”强调来源、版本、质量、责任和使用边界；“数据产品”进一步强调稳定使用者、交付接口和持续运营。三者描述的是不同工程成熟度，不宜作为同义词替换。

### F.3.2 脱敏、去标识化与匿名化

“脱敏”泛指降低敏感信息暴露风险的工程处理；“去标识化”强调移除或替换能够直接关联个体的标识符；“匿名化”通常意味着在适用语境下无法合理恢复到特定个体的更强状态。具体判断还需结合数据、攻击能力、业务环境和适用法域。

### F.3.3 可用、可训练与可发布

数据能够被程序读取，不等于适合训练；适合内部训练，也不等于允许公开发布。可训练性需要考虑质量、任务匹配和评测污染，可发布性还需要考虑授权、个人信息、商业秘密、安全风险、再分发条款和撤回机制。

### F.3.4 去重与去污染

去重关注数据内部的重复样本，去污染关注受控集合之间不应存在的信息泄漏。两者可能使用相似的匹配算法，但治理目标、比较范围和处置规则不同。

### F.3.5 指标、评测结果与工程质量

单个指标是特定测量口径下的数值；评测结果还包括数据版本、切片表现、统计不确定性和失败样本；工程质量则进一步包括稳定性、成本、可追溯性、可回滚性和合规边界。三者不应被简化为同一个“分数”。

### F.3.6 智能体轨迹与日志

日志是系统运行记录的载体，智能体轨迹是能够表达状态、决策、工具调用、返回结果和后续动作的结构化事件链。日志只有具备必要字段和关联关系时，才能用于轨迹回放、评测和训练。

### F.3.7 安全、隐私与合规

安全关注系统和数据免受未授权访问、破坏或滥用；隐私关注个人或群体信息的适当处理与暴露控制；合规关注行为是否满足适用法律、合同、制度和行业要求。采用某项安全或隐私技术不自动构成合规结论。

### F.3.8 模型与系统

模型是系统中的算法组件。面向业务交付的智能系统通常还包括数据、检索、规则、工具、缓存、权限、监控和人工流程。将系统行为全部归因于模型，会掩盖数据和工程链路中的问题。

## F.4 英文术语反查索引

表 F-2 用于从英文术语反查本书采用的中文主称。

*表 F-2：英文术语反查索引。来源：本书整理。*

| 英文术语 | 中文主称 | 英文术语 | 中文主称 |
| :-- | :-- | :-- | :-- |
| Agent | 智能体 | Annotation Agreement | 标注一致性 |
| Audit Trail | 审计轨迹 | Data Asset | 数据资产 |
| Data Card | 数据卡片 | Data Contract | 数据契约 |
| Data Contamination | 数据污染 | Data Engineering | 数据工程 |
| Data Engineering Agent | 数据工程智能体 | Data Governance | 数据治理 |
| Data Lineage | 数据谱系 | Data Product | 数据产品 |
| Data Quality | 数据质量 | Data Slice | 数据切片 |
| Data Snapshot | 数据快照 | Data Version | 数据版本 |
| DataOps | 数据运营 | Decontamination | 去污染 |
| Deduplication | 去重 | Differential Privacy | 差分隐私 |
| Direct Preference Optimization | 直接偏好优化 | Federated Learning | 联邦学习 |
| Foundation Model | 基础模型 | Homomorphic Encryption | 同态加密 |
| Large Language Model | 大语言模型 | Model Card | 模型卡片 |
| Multimodal Large Language Model | 多模态大模型 | Privacy-Enhancing Technologies | 隐私增强技术 |
| Quality Gate | 质量门禁 | Reinforcement Learning from Human Feedback | 人类反馈强化学习 |
| Reproducibility | 可复现性 | Retrieval-Augmented Generation | 检索增强生成 |
| Rollback | 回滚 | Secure Multi-Party Computation | 安全多方计算 |
| Supervised Fine-Tuning | 指令微调 | Synthetic Data | 合成数据 |
| Tool Use | 工具调用 | Trusted Execution Environment | 可信执行环境 |
| Write-back | 回写 | Observability | 可观测性 |

## 参考文献

Gebru T, Morgenstern J, Vecchione B, Vaughan J W, Wallach H, Daumé H, Crawford K (2021) Datasheets for Datasets. Communications of the ACM 64(12):86-92. https://doi.org/10.1145/3458723.

Mitchell M, Wu S, Zaldivar A, Barnes P, Vasserman L, Hutchinson B, Spitzer E, Raji I D, Gebru T (2019) Model Cards for Model Reporting. In: Proceedings of the Conference on Fairness, Accountability, and Transparency, pp 220-229. https://doi.org/10.1145/3287560.3287596.

Pushkarna M, Zaldivar A, Kjartansson O (2022) Data Cards: Purposeful and Transparent Dataset Documentation for Responsible AI. In: Proceedings of the 2022 ACM Conference on Fairness, Accountability, and Transparency, pp 1776-1826. https://doi.org/10.1145/3531146.3533231.
