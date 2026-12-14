# 项目九：隐私保护数据流水线

<div class="chapter-authors">刘中一；徐鑫；穆冠霖</div>

## 摘要

本项目（简称 P09）聚焦敏感数据进入训练、分析与共享链路之前的前置治理过程。本章超越单点脱敏技巧，重点说明如何将控制边界、敏感记录处理、安全运营响应与自动化验收组织为一条端到端的隐私保护数据流水线。

本章沿四条主线展开：

* 控制边界与隐私规格：明确合规范围、数据分类策略、角色访问边界与隐私增强技术选项。
* 敏感记录处理链：执行个人可识别信息（Personally Identifiable Information，PII）检测、差异化去标识化、隔离分区与存储路由。
* 运营与响应机制：将访问告警、审计日志、运行前预检（preflight）、事故模拟（incident simulation）与事后复盘（postmortem）纳入主流程。
* 评估与验收机制：通过结构化指标、标准交付物与检查脚本校验代码、中间产物和报告的一致性。

按工程执行顺序，本章对应一条完整的治理链路：

**合规范围定义 -> 分类策略 -> 访问边界 -> 敏感记录处理 -> 隔离与告警 -> 运行前预检 -> 事故模拟 -> 指标评估 -> 项目检查**

这一结构旨在将隐私治理从局部脚本动作提升为可复现、可审阅、可验收的工程体系。

---

## 关键词

隐私保护；个人可识别信息（PII）检测；去标识化；合规流水线；审计响应

## 项目目标与读者收获

本项目以“隐私保护数据流水线”为核心案例，目标是把 PII 检测、风险分类、差异化脱敏、审计留痕和自动化检查组织为标准化的隐私处理链。读者完成本章后，应能够识别隐私治理场景下的关键数据对象、拆分工程控制层、设置可核查的验收指标，并将该架构方法迁移至相近的数据工程任务中。

## 场景约束与数据边界

本案例采用确定性规则与全合成示例数据验证治理链路，不构成法律意见，亦不替代正式的数据保护影响评估（Data Protection Impact Assessment，DPIA）或生产级隐私计算平台。明确上述边界有助于保证案例的可复现性与可审计性；当数据规模、数据来源、授权许可、权限范围或部署环境发生变化时，团队必须重新评估抽样策略、识别阈值、运行成本与合规要求。

本项目与[附录B：合规与上线检查清单](../appendix_b_compliance_and_release_checklist.md)紧密衔接。P09 产出隐私处理链、审计日志、预检结果与事故复盘等项目级产物，附录B则将这些产物转化为发布门禁、下线撤回路径与角色分工清单。复用本案例时，应将本章生成的规格文件、分类结果、脱敏产物、审计日志、预检报告和复盘记录逐项映射至附录B的检查门禁，将其作为正式发布证据管理。隐私治理边界可参考欧盟《通用数据保护条例》（General Data Protection Regulation，GDPR）(European Union 2016) 与美国国家标准与技术研究院（National Institute of Standards and Technology，NIST）隐私框架 (NIST 2020)，在中国大陆语境下还应结合《中华人民共和国网络安全法》《中华人民共和国数据安全法》与《中华人民共和国个人信息保护法》落实本地合规要求；技术选项则可结合差分隐私（Differential Privacy，DP）(Dwork and Roth 2014) 与联邦学习综述 (Kairouz et al. 2021) 理解。

## 架构决策

本项目采用“隐私规格定义、PII 检测、风险分类、差异化脱敏、分区隔离、审计留痕与项目检查”的分层架构路径。该设计优先保障输入输出契约清晰、版本可追踪、异常可定位且结果可独立复核，避免将全部控制逻辑耦合进一次性脚本中。

## 样本 schema / 数据流

核心数据流如代码清单P09-1 所示，依次串联识别、分级、去标识化与审计检查四个环节。

```text
原始记录 -> PII 检测 -> 数据分类 -> 脱敏/去标识化 -> 风险标签 -> 审计与检查报告
```

*代码清单P09-1：隐私保护数据流水线核心数据流*

样本 schema 至少应保留 `id`、`source`、`content_or_payload`、`metadata`、`quality_signals`、`split_or_stage` 与 `audit_trace` 等通用治理字段；在 P09 配套实现中，这些概念进一步细化为 `record_id`、`source_type`、`domain`、`owner_team`、`payload`、`sensitivity_level`、`pii_detections` 与 `requires_quarantine` 等具体字段，以满足分类、路由与验收检查的接口约定。

## 核心实现片段

正文仅保留能够体现架构取舍与控制边界的关键代码片段，完整脚本、环境锁定文件与交互式代码 Notebook 均维护于配套仓库 `code/zh/project_9_privacy_pipeline/` 中。代码剖析重点围绕输入输出契约、判定规则、安全局限、异常处理与验收接口展开。

## 实验或验收指标

本案例的验收指标涵盖 PII 检测分布与覆盖情况、误报与漏报复核样本、脱敏字段覆盖范围、审计事件完整性、告警处置率、预检通过率及检查脚本通过率。若将本架构迁移至生产、课程教学、科研实验或公开复现环境，还应同步记录代码版本、依赖环境快照、随机种子（若引入模型识别）、人工抽检比例及失败样本复盘记录。

表P09-1 从识别处理、审计留痕、发布门禁与合规边界四个维度汇总了本项目的出版验收口径。

*表 P09-1：隐私流水线出版验收表*

| 验收维度 | 指标/证据 | 出版复核口径 |
| --- | --- | --- |
| 识别与处理 | PII 检出分布、误报/漏报复核样本和脱敏字段覆盖 | 每类敏感字段均需明确规则来源、处理动作与复核样例 |
| 审计留痕 | 策略命中情况、审计日志完整性和事故/复盘记录 | 合规材料需可追踪至数据主体、处理依据与操作角色 |
| 发布门禁 | 预检结果、版本冻结、撤回路径和责任人 | 与附录B逐项对齐，确认发布、下线、撤回与复盘证据完整 |
| 合规边界 | 跨境传输、过度脱敏、权限误配和保留期限风险 | 严禁将演示型原型表述为完整法规合规结论 |

## 成本、风险与合规边界

在工程投入方面，主要成本来自检测规则与词典维护、高敏样本人工复核、密钥/令牌库运维以及合规台账留存；核心风险则集中在漏脱敏、过度脱敏导致分析结构失效、元数据二次泄露、跨境传输越界及角色权限误配。此外，配套脚本中的 8 条示例记录均为人工构造的虚构数据（采用 `example.com`、`corp.test`、`startup.test`、`test.org` 等测试域名及虚构编号），不含任何真实个人信息；一旦接入真实业务或外部语料，团队必须留存数据来源许可、数据处理协议（Data Processing Agreement，DPA）、授权范围、脱敏策略版本、外部服务调用记录及人工复核日志。

## 常见失败模式

本类流水线常见的工程失效模式包括：输入分布偏离导致正则漏检（例如非标准格式的姓名、地址或跨区域电话号码）、上游产物缺失或脚本乱序执行引发 `FileNotFoundError` 或空列表静默通过、默认分类策略按“失败放行（fail-open）”处理未知数据源、脱敏输出意外携带原始检测明细导致元数据泄露、正则全局替换引发子串误伤，以及检查脚本未向持续集成系统返回非零退出码导致失败静默放过。排查故障时，应先核查数据边界与 `data/processed/` 下的中间产物，再依次定位规则逻辑、环境配置与编排流程。

## 可复现资源说明

本项目配套资源位于仓库目录 `code/zh/project_9_privacy_pipeline/`，包含 6 个纯 Python 标准库源码文件（`src/build_privacy_specs.py`、`src/run_privacy_pipeline.py`、`src/simulate_privacy_ops.py`、`src/evaluate_privacy_pipeline.py`、`src/run_p9_checks.py` 与 `src/pipeline_utils.py`）、环境配置文件（`environment.yml` 与 `environment.lock.yml`）以及项目说明文档（`README.md`）。对应全流程源码展示 Notebook 位于 `code/zh/ipynb/p09_project_9_privacy_pipeline_full_pipeline.ipynb`。运行环境仅要求 Python 3.12 标准库（推荐 Conda 环境 `p9-privacy`），无需 GPU 或外部网络接口；仓库根目录同时提供统一冒烟检查脚本 `python scripts/run_all_project_smoke_tests.py --project P9`（追加 `--full` 可执行产物级全量校验）。

## 1. 项目背景：隐私保护数据流水线的必要性

随着训练语料、业务日志与分析型数据平台规模持续扩张，工程团队普遍面临两难局面：原始数据天然混杂身份标识、财务账号、薪资记录、医疗信息等高敏感属性，但业务与算法团队又需要尽快将数据送入统一平台进行建模、分析或共享。

在此类场景下，风险远不止“是否删除了某个邮箱字段”，而取决于上游整条治理链路是否被系统化设计。团队必须回答以下五个工程问题：

* 原始记录与脱敏结果是否实现了物理或逻辑分区隔离；
* 哪些角色有权访问原始数据，哪些角色仅能读取去标识化产物；
* 当有用户绕过常规审批发起导出时，系统能否及时触发告警；
* 面对越权访问尝试，系统是否具备隔离遏制与事后复盘机制；
* 项目如何输出可机器校验的证据，证明上述控制措施已在运行中生效，而未停留在说明文档中。

P09 正是面向上述治理需求构建的参考案例。其工程重点在于将分类策略、权限边界、差异化脱敏、分区隔离、审计告警、运行前预检与事故复盘整合为统一的隐私处理体系，满足高敏感记录进入训练或分析平台之前的入口安全控制要求。

该案例展示的是一种**治理驱动的数据工程**范式：

> 成熟的隐私流水线绝非单一正则表达式脚本，而是一套能够明确责任边界、执行分级控制并持续产出验证证据的运行模型（operating model）。

---

## 2. 项目目标与边界

### 2.1 项目目标

本项目聚焦以下四项工程目标。

**目标一：建立可解释的隐私规格层。**
在读取数据之前，先显式定义场景域、合规目标、风险控制目标、敏感分级、访问角色与隐私增强技术选项，使项目以“控制边界定义”为起点，再进入具体文本处理。

**目标二：建立面向敏感记录的处理链路。**
从原始记录出发，顺序完成数据源与内容联合分类、PII 检测、差异化去标识化、受限记录隔离与告警生成，形成可复现的标准处理流程。

**目标三：建立安全运维与事故响应机制。**
将运行前预检、事故模拟与事后复盘纳入主流程，使流水线既能支撑常规批处理，也能呈现异常越权发生时的检测、遏制与整改路径。

**目标四：形成可验证的工程交付资产。**
除处理后的 JSON 与按行分隔的 JSON（JSONL）数据产物外，还同步输出结构化指标文件、主报告、测试结果与验收报告，确保代码实现、产物状态与报告叙述保持一致。

### 2.2 项目边界

为保证案例清晰可复现，本项目显式划定了四项边界。

#### 1）数据规模边界

当前配套代码使用 8 条人工构造的敏感记录样本集，聚焦验证治理链路的完整结构与控制一致性，不用于评估高并发或大规模分布式吞吐性能。

#### 2）场景边界

样本覆盖三个典型高敏业务域：医疗支持（`healthcare_support`）、人力资源（HR）薪资（`payroll_hr`）与金融“了解你的客户”（Know Your Customer，KYC，`financial_kyc`）。这三类场景足以体现常见敏感数据治理难点，但尚未覆盖广告归因、跨境数据流转、多租户软件即服务（Software as a Service，SaaS）或大规模预训练语料供应链等更复杂环境。

#### 3）技术实现边界

规格层纳入了差分隐私（DP）、可信执行环境（Trusted Execution Environment，TEE）、全同态加密（Fully Homomorphic Encryption，FHE）与令牌化（tokenization）四类隐私技术选项，但其中前三种仅停留在选型说明与架构位点层，未在演示脚本中提供生产级密码学或硬件实现。若将治理对象延伸至大语言模型（Large Language Model，LLM）应用侧安全边界，还应结合开放全球应用程序安全项目（Open Worldwide Application Security Project，OWASP）大模型应用十大风险清单 (OWASP Foundation 2025) 排查提示注入、敏感信息泄露与工具误用风险。

#### 4）治理能力边界

本项目已贯通分类、隔离、审计、预检与事故复盘等核心控制环节，但在跨系统身份权限联动、多级导出审批流、持续在线异常监测与自动化例外回收方面，仍需结合企业现有安全基础设施进一步扩展。

### 2.3 边界说明的作用

边界界定越清晰，工程案例的可信度与可迁移性就越高。技术实践追求的应是面向现实约束的实用方法论，而非包揽一切的理想化假设：

> 在有限样本、有限工期与有限实现深度的前提下，如何把隐私治理项目做成可运行、可校验的端到端工程样板，避免停留在抽象概念层面？

---

## 3. 项目定位：P09 的能力链位置

从大模型与数据工程的整体能力链来看，P09 位于模型训练之前的**入库前治理**与**前置安全控制**环节。

全书多数项目章节重点探讨以下四类问题：

* 如何构造预训练与微调语料；
* 如何设计监督信号与任务模板；
* 如何开展能力评测与偏好对齐；
* 如何推进推理优化与业务系统集成。

P09 则专门回应另一类容易被忽视的前置问题：

* 当源数据本身携带隐私与合规风险时，系统如何判定访问权限、准出范围、隔离对象、审计留痕粒度以及异常发生后的追责路径？

因此，本章关注的核心命题是：

> 当敏感数据进入智能系统之前，如何将数据治理链路设计为可执行、可验证、可解释的工程流程？

这一前置控制定位构成了 P09 区别于常规数据生产流水线的关键特征。

---

## 4. 整体架构：从隐私规格到项目检查的处理流水线

图P09-1 给出了 P09 隐私保护数据流水线的三层总体架构与控制流向。

![图 P09-1：P09 隐私保护数据流水线总体架构](../../images/part14/p09/Liu-Project09-Fig01.svg)
*图 P09-1：P09 隐私保护数据流水线总体架构*

从工程职责划分，该流水线可拆解为以下三层。

### 4.1 第一层：策略与边界定义层

该层明确“系统需要保护哪些对象、遵循何种规则与权限约束”，核心产物包括：

* 合规范围定义（`compliance_scope.json`）
* 数据分类策略（`classification_policy.json`）
* 角色访问策略（`access_policy.json`）
* 隐私技术选项清单（`privacy_tech_options.json`）

### 4.2 第二层：数据处理与控制执行层

该层定义“敏感记录进入系统后具体触发哪些处理与控制动作”，涵盖：

* 原始敏感记录构造与入库
* 基于规则的 PII 检测
* 结合数据源与命中结果的敏感级别判定
* 按字段类型执行移除、掩码与令牌化
* 受限级（`restricted`）记录路由隔离
* 访问告警与审计日志输出

### 4.3 第三层：验证与运维反馈层

该层负责持续核验“既有控制措施是否按预期运行”，包含：

* 运行前预检（`preflight_checklist.json`）
* 越权导出事故模拟（`incident_simulation.json`）
* 结构化事后复盘（`postmortem_report.json`）
* 自动化指标评估与报告生成（`p9_metrics.json`、`p9_report.md`）
* 命令级与产物级检查脚本（`run_p9_checks.py`）

上述三层（规则与范围定义层、处理与控制执行层、验证与运维反馈层）共同构成了 P09 的完整工程骨架，将重心落在隐私规格生成、控制动作执行与治理证据沉淀之上。

---

## 5. 工程前置：隐私流水线需要先明确哪些关键面

隐私保护流水线需要由控制目标、处理规则、安全运营机制与验收标准协同支撑，而非单一脱敏脚本的简单放大。在编写具体处理代码之前，应先固定四个关键工程面。

### 5.1 合规目标与策略定义面

该工程面负责明确合规目标、敏感等级划分、角色访问边界和典型违规情形，确保后续技术实现始终受控于既定治理目标，避免陷入零散的局部处理技巧。

### 5.2 数据处理与产物编排面

该工程面负责任务编排、JSON/JSONL 标准产物输出、目录规范化（区分 `data/processed/` 与 `data/reports/`）、处理逻辑持久化以及与评估脚本的接口衔接，从而保障处理链路可复现、可复核。

### 5.3 安全运营与响应机制面

该工程面负责访问告警、审计日志、运行前预检、事故响应与复盘记录，使控制策略既落实在数据处理脚本中，又融入日常运维巡检流程中。

### 5.4 评估验证与验收面

该工程面负责核验源码能否正常编译、报告与指标是否一致、必选产物是否齐全、目标直接 PII 是否已按规则清除，以及总体检查状态是否满足通过条件。

### 5.5 关键面的前置性

隐私治理项目最常见的失败原因往往在于关键控制面未能提前固化，而非某条正则表达式编写失误，具体表现为：

* 分类与合规策略定义含糊；
* 角色权限模型缺少独立审核；
* 例外审批流程缺少明确承接方；
* 评估报告与底层产物口径脱节；
* 事故发生后缺少可追溯的定位证据。

因此，在启动编码前先完整定义上述四个控制面，是降低后期返工与合规风险的前提。图P09-2 展示了这四个关键工程面之间的协同关系及反馈路径。

![图 P09-2：P09 隐私流水线关键工程面图](../../images/part14/p09/Liu-Project09-Fig02.svg)
*图 P09-2：P09 隐私流水线关键工程面图*

---

## 6. 隐私规格层：规则先行的处理链

P09 推荐执行顺序中的第一个脚本是 `src/build_privacy_specs.py`。这一入口安排明确体现了“规则先行于数据”的设计原则：在读取任何业务记录之前，流水线首先将合规范围、分类策略、访问边界与隐私技术选项固化为 `data/processed/` 下的结构化 JSON 规格文件。

### 6.1 合规范围文件

在许多工程实现中，“为何要保护特定字段”往往隐含在代码注释或口头约定里。P09 通过 `src/build_privacy_specs.py` 中的 `build_scope()` 将其显式持久化为 `compliance_scope.json`，带来三方面收益：

* 在流水线启动之初即将工程目标与合规、风险语言对齐；
* 让后续评估与检查脚本能够直接读取作用域配置，减少隐性假设；
* 为跨团队评审提供结构化的边界说明，避免临时拼装规则。

代码清单P09-2 展示了 `build_scope()` 的具体实现。

```python
def build_scope() -> dict:
    return {
        "pipeline_goal": (
            "Build a reproducible privacy-preserving data processing "
            "pipeline for highly sensitive records."
        ),
        "example_domains": ["healthcare_support", "payroll_hr", "financial_kyc"],
        "compliance_targets": [
            "least_privilege",
            "auditability",
            "de-identification before analytics",
            "incident response readiness",
        ],
        "risk_goals": [
            "prevent direct PII leakage to analytics consumers",
            "separate raw storage from redacted processing zones",
            "log suspicious access and export attempts",
        ],
    }
```

*代码清单P09-2：合规范围定义逻辑*

这一数据结构表明，P09 的设计起点是可核验的控制目标与风险边界，随后再据此派生具体的处理与脱敏动作。

### 6.2 分类策略的枢纽作用

分类策略一旦显式化，后续多数控制动作便具备统一依据，例如：

* 哪些数据源类型（`source_type`）默认归为受限级（`restricted`）；
* 哪些字段模式需要执行令牌化（`tokenize`）；
* 哪些字段更适合采用掩码（`mask`）或直接移除（`remove`）；
* 当文本中未命中显式 PII 正则时，应按何种默认敏感等级兜底。

代码清单P09-3 展示了 `src/build_privacy_specs.py` 中 `build_classification_policy()` 对敏感级别、数据源默认值和 PII 规则的结构化组织方式。

```python
def build_classification_policy() -> dict:
    return {
        "sensitivity_levels": [
            {
                "level": "restricted",
                "description": "direct PII, health identifiers, payroll details, bank data",
            },
            {"level": "confidential", "description": "internal case details and support notes"},
            {"level": "internal", "description": "aggregate metrics and sanitized analytics outputs"},
        ],
        "source_types": [
            {"source_type": "support_ticket", "default_level": "confidential"},
            {"source_type": "employee_payroll", "default_level": "restricted"},
            {"source_type": "kyc_form", "default_level": "restricted"},
            {"source_type": "analytics_export", "default_level": "internal"},
        ],
        "pii_rules": [
            {"pattern_name": "email", "action": "tokenize"},
            {"pattern_name": "phone", "action": "mask"},
            {"pattern_name": "ssn", "action": "remove"},
            {"pattern_name": "bank_account", "action": "tokenize"},
            {"pattern_name": "patient_id", "action": "tokenize"},
        ],
    }
```

*代码清单P09-3：数据分类与 PII 规则定义逻辑*

### 6.3 访问策略的前置约束

不少工程项目习惯在数据处理完成后，再于文档末尾补充“仅管理员可访问原始数据”。P09 则在规格层同步生成 `access_policy.json` 与 `privacy_tech_options.json`，其中前者显式声明 5 类角色（`privacy_admin`、`data_processor`、`analyst`、`auditor`、`incident_responder`）、4 条边界约束和 4 个加密存储分区，后者记录差分隐私、TEE、FHE 与令牌化的适用位点与成本权衡。将权限与技术选型前置固化，能够防止“未获授权的角色先接触原始数据”这一高代价失误。

图P09-3 展示了隐私规格层四类核心产物之间的关联及其对下游处理链的约束路径。

![图 P09-3：隐私规格层四类产物关系图](../../images/part14/p09/Liu-Project09-Fig03.svg)
*图 P09-3：隐私规格层四类产物关系图*

---

## 7. 原始记录与场景构造：小样本的治理覆盖

配套脚本中的原始样本集共有 8 条全合成记录，数量精简但结构覆盖完整：它们横跨 3 个高敏业务域、4 类数据源类型，并映射到 5 类访问角色模型。所有示例均采用虚构姓名、虚构编号及 `example.com`、`corp.test`、`startup.test`、`test.org` 等保留测试域名，不包含任何真实个人数据。

### 7.1 小样本的结构覆盖能力

本案例聚焦治理链路的**方法演示与结构校验**，而非大样本统计推断。只要最小样本集覆盖以下四类典型形态，即可支撑端到端复现：

* 医疗支持工单中的患者编号（`patient_id`）、电子邮箱与电话号码；
* 人力资源薪资记录中的美国社会安全号码（Social Security Number，SSN）、调薪备注与工资周期；
* 金融 KYC 表单中的电子邮箱、银行账号与风险审核状态；
* 分析导出记录（`analytics_export`）中不含直接个人标识的低敏聚合统计信息。

### 7.2 样本构造方式

`src/run_privacy_pipeline.py` 中的 `build_raw_records()` 直接内嵌了全部 8 条合成记录。代码清单P09-4 节选了前 3 条代表性记录（`rec_001` 至 `rec_003`），分别对应医疗支持、薪资管理与金融 KYC 三个场景域。

```python
def build_raw_records() -> list[dict]:
    return [
        {
            "record_id": "rec_001", "source_type": "support_ticket",
            "domain": "healthcare_support", "owner_team": "care_ops",
            "payload": ("Patient John Lee, patient id PT-483920, "
                        "email john.lee@example.com, phone 415-555-2198 "
                        "asked about claim denial."),
        },
        {
            "record_id": "rec_002", "source_type": "employee_payroll",
            "domain": "payroll_hr", "owner_team": "hr_ops",
            "payload": ("Employee Marta Chen SSN 342-19-8842 "
                        "salary adjustment note for payroll cycle 2026-04."),
        },
        {
            "record_id": "rec_003", "source_type": "kyc_form",
            "domain": "financial_kyc", "owner_team": "fin_ops",
            "payload": ("KYC form for beta@corp.test with bank account "
                        "998877665544 and risk review pending."),
        },
    ]
```

*代码清单P09-4：合成敏感记录样本构造（节选）*

内嵌最小合成样本的优势在于零外部下载依赖、零真实隐私合规风险且运行结果完全确定；相应地，它主动舍弃了真实业务文本中的噪声复杂度，以换取原型验证与回归测试阶段的高可复现性。

### 7.3 场景样本的构造依据

在隐私工程文档中，仅笼统说明“准备了若干测试样例”缺乏评审价值。更规范的做法是逐项交代样本覆盖的业务域、字段模式及其对应的下游控制动作。图P09-4 汇总了 P09 原始样本在业务域、敏感字段类型与数据源类型三个维度上的覆盖映射关系。

![图 P09-4：原始敏感记录场景覆盖图](../../images/part14/p09/Liu-Project09-Fig04.svg)
*图 P09-4：原始敏感记录场景覆盖图*

---

## 8. PII 检测：识别规则作为处理入口

敏感记录进入数据处理层后，第一步执行的是 PII 检测。在 P09 中，这一入口采用规则驱动实现：电子邮箱、电话号码、SSN、银行账号与患者编号分别由独立的预编译正则表达式进行匹配。

### 8.1 规则法作为起点

在最小可复现案例中，将规则法作为第一道防线具有三项工程优势：

* 可解释性强：每条命中结果都能准确回溯至触发它的具体规则名称；
* 边界可控：误报与漏检可直接定位到特定正则模式进行修订；
* 结果确定：在任意兼容 Python 3.12 的环境中重复执行均可得到一致输出。

代码清单P09-5 展示了 `src/run_privacy_pipeline.py` 中的 5 条正则模式与 `detect_pii()` 检测函数。

```python
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"\b\d{3}-\d{3}-\d{4}\b")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
BANK_RE = re.compile(r"\b\d{10,12}\b")
PATIENT_RE = re.compile(r"\bPT-\d{4,6}\b")


def detect_pii(text: str) -> list[dict]:
    detections = []
    for pattern_name, regex in [
        ("email", EMAIL_RE),
        ("phone", PHONE_RE),
        ("ssn", SSN_RE),
        ("bank_account", BANK_RE),
        ("patient_id", PATIENT_RE),
    ]:
        for match in regex.finditer(text):
            detections.append({"pattern_name": pattern_name, "match": match.group(0)})
    return detections
```

*代码清单P09-5：基于正则表达式的 PII 检测逻辑*

### 8.2 检测结果作为数据资产

许多脚本在匹配到敏感字符串后便就地替换，不保留任何结构化识别记录。P09 则在 `classified_records.jsonl` 中显式保留 `pii_detections` 字段，使评估脚本能够统计各类 PII 的分布情况，检查脚本也能验证规则是否实际触发。

需要特别提示一项生产安全边界：`pii_detections` 中的 `match` 字段记录了原始敏感明文。在 P09 的演示型原型（非生产示例）中，`run_privacy_pipeline.py` 通过浅拷贝 `classified` 记录并仅覆写 `payload` 生成 `redacted_records.jsonl`，以方便本地演示与比对；若迁移至生产环境，写入脱敏区（`redacted_zone`）的记录**必须剥离包含明文 `match` 的检测明细**，仅允许将完整检测证据留存在受限的审计区（`audit_zone`）或原始区（`raw_zone`）中，避免元数据造成二次泄露。

### 8.3 当前检测分布及其工程含义

运行 `src/run_privacy_pipeline.py` 与 `src/evaluate_privacy_pipeline.py` 后，`data/reports/p9_metrics.json` 记录了全部 5 类规则的 13 处命中分布：`email=5`、`phone=3`、`patient_id=2`、`bank_account=2`、`ssn=1`（其中 `ssn=1` 来自 `rec_002` 的薪资调整记录）。即便在 8 条样本的极小规模下，检测规则也实现了跨全部五种标识符模式的最小覆盖。图P09-5 展示了检测规则流水线及主要命中频次分布（图中列示了频次较高的 4 类规则，`ssn` 另有 1 处命中，完整统计以 `p9_metrics.json` 为准）。

![图 P09-5：PII 检测规则与命中分布图](../../images/part14/p09/Liu-Project09-Fig05.svg)
*图 P09-5：PII 检测规则与命中分布图*

---

## 9. 分类逻辑：数据源类型与 PII 的联合判定

稳健的隐私分级需要综合考量数据来源属性与文本实际内容，单一维度均存在明显盲区。代码清单P09-6 展示了 `src/run_privacy_pipeline.py` 中 `classify_record()` 的双信号联合判定逻辑。

```python
def classify_record(record: dict, classification_policy: dict) -> dict:
    source_type_map = {
        item["source_type"]: item["default_level"]
        for item in classification_policy["source_types"]
    }
    detections = detect_pii(record["payload"])
    sensitivity = source_type_map.get(record["source_type"], "internal")
    if detections:
        sensitivity = "restricted"
    return {
        **record,
        "sensitivity_level": sensitivity,
        "pii_detections": detections,
        "requires_quarantine": sensitivity == "restricted",
    }
```

*代码清单P09-6：数据源类型与 PII 检测联合分类逻辑*

### 9.1 双信号分类避免的两类误判

这一联合逻辑可规避两类典型分级失误：

第一，仅依据数据源类型分级会漏掉内容越界异常。例如，默认归类为 `confidential` 的客服工单（`support_ticket`）中一旦出现明确邮箱、电话或患者编号，若仍沿用默认级别，将导致高敏内容流入低防区；`classify_record()` 通过命中即升级为 `restricted` 补齐了该缺口。

第二，仅依赖正则命中又会忽视业务语义。对于 `employee_payroll` 或 `kyc_form` 这类高敏来源，即便单条文本暂未匹配到显式正则表达式，依据策略默认等级仍会维持在 `restricted`。

此外，从失败处理角度需注意一行细节：代码中 `source_type_map.get(record["source_type"], "internal")` 对未登记的数据源类型采取了降级为 `"internal"` 的“失败放行（fail-open）”默认策略。在生产级隐私治理中，遇到未在策略表注册的新数据源类型应改为**失败关闭（fail-closed）**——默认划入 `"restricted"` 并触发隔离待审，直至数据负责人完成敏感度定级。

### 9.2 `requires_quarantine` 作为控制信号

相比仅输出静态文本标签的做法，P09 进一步在分类记录中生成布尔控制信号 `requires_quarantine`，将敏感度定级直接绑定到下游的隔离路由动作。这体现了治理工程的一项核心设计原则：

> 具备工程约束力的分类结果不仅标明“数据属于何种级别”，更直接驱动系统执行相应的存储与拦截动作。

### 9.3 分类与隔离结果解读

根据 `data/reports/p9_metrics.json` 的统计结果，8 条原始记录中有 7 条被判定为 `restricted`，且全部 7 条均触发隔离（仅 `rec_005` 属于不含直接 PII 的 `analytics_export` 聚合记录，保持为 `internal`）。这一高敏占比与案例定位一致：样本集旨在集中验证高风险记录的分级与隔离路径，而非构造大量低风险背景样本。图P09-6 总结了数据源默认级别、PII 检测覆写与隔离信号触发之间的决策关系。

![图 P09-6：分类判定与隔离触发关系图](../../images/part14/p09/Liu-Project09-Fig06.svg)
*图 P09-6：分类判定与隔离触发关系图*

---

## 10. 脱敏与去标识化：差异化去标识策略

工程实践中最常见的简化做法是将全部敏感字段统一替换为 `***`。这种方式虽然实现简单，但会同时引入两个问题：

* 破坏下游分析所需的跨记录实体一致性结构；
* 无法针对不同敏感度字段实施相匹配的保护强度。

P09 在 `src/run_privacy_pipeline.py` 的 `redact_payload()` 中设计了令牌化（`tokenize`）、掩码（`mask`）与移除（`remove`）三种差异化策略，如代码清单P09-7 所示。

```python
def redact_payload(text: str, detections: list[dict]) -> str:
    redacted = text
    for detection in detections:
        match = detection["match"]
        if detection["pattern_name"] in {"email", "bank_account", "patient_id"}:
            replacement = hash_token(match)
        elif detection["pattern_name"] == "phone":
            replacement = "***-***-" + match[-4:]
        else:
            replacement = "[REMOVED_SSN]"
        redacted = redacted.replace(match, replacement)
    return redacted
```

*代码清单P09-7：按 PII 类型分流的差异化脱敏逻辑*

### 10.1 令牌化、掩码与移除的分工

三种策略对应不同的数据效用与风险权衡：

* **令牌化（`tokenize`）**：适用于电子邮箱、银行账号与患者编号等需保留“同一实体可关联性”但不应暴露原值的字段；
* **掩码（`mask`）**：适用于电话号码等可保留末四位以辅助运维核对、同时隐藏主体号段的字段；
* **移除（`remove`）**：适用于 SSN 等极高敏感度且下游分析无需保留关联结构的字段。

从边界与失效处理角度看，代码清单P09-7 仍有两项原型局限需在生产化时修正：其一，`else` 分支将未显式列出的模式硬编码替换为 `"[REMOVED_SSN]"`，且使用全局字符串替换 `str.replace()`，扩展新 PII 类型时应改为基于策略字典映射并按正则起止位置 `(start, end)` 执行精准替换；其二，当前 5 条正则仅针对结构化标识符，样本中的自然人姓名（如 `rec_001` 中的 `John Lee` 与 `rec_002` 中的 `Marta Chen`）仍保留在脱敏后的 `payload` 中，因此该步骤属于**基础规则脱敏**，不可等同于法律意义上的不可逆匿名化。

### 10.2 `hash_token()` 的作用与安全局限

辅助工具模块 `src/pipeline_utils.py` 中的 `hash_token()` 通过 SHA-256 生成固定前缀令牌，如代码清单P09-8 所示。

```python
def hash_token(value: str) -> str:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
    return f"tok_{digest[:12]}"
```

*代码清单P09-8：基于 SHA-256 的哈希令牌生成逻辑*

在这一离线演示型原型（非生产示例）中，无盐确定性哈希能让相同原值稳定映射到同一令牌，既隐藏了明文标识符，又便于复现核对与弱关联分析。但必须明确其**生产安全局限**：对电话号码、顺序患者编号、固定格式账号等低熵标识符使用无盐 SHA-256，极易遭受字典枚举与彩虹表逆向重识别；同时将摘要截断为 12 位十六进制字符（48 比特）在大规模语料下存在碰撞风险。在生产系统中，应替换为由密钥管理系统（Key Management Service，KMS）或硬件安全模块（Hardware Security Module，HSM）托管轮换密钥的带密钥哈希（HMAC-SHA256），或引入带访问审计的专用令牌库（token vault）。

### 10.3 策略差异的必要性

隐私工程中应避免用笼统的“已脱敏”一词掩盖处理细节。清晰的工程实现需要显式区分各字段的控制意图、保留效用与残余风险。图P09-7 汇总了 P09 针对五类 PII 所选用的去标识化策略及转换形式。

![图 P09-7：不同 PII 类型的去标识化策略图](../../images/part14/p09/Liu-Project09-Fig07.svg)
*图 P09-7：不同 PII 类型的去标识化策略图*

---

## 11. 存储分区与隔离：结果与原始数据的分区控制

即使完成了字段级去标识化，若原始高敏记录与脱敏产物仍混存于同一逻辑存储区域且共用访问权限，泄露风险依然高企。

P09 在 `src/run_privacy_pipeline.py` 中通过 `build_isolation_plan()` 显式定义了四类存储分区：原始区（`raw_zone`）、隔离区（`quarantine_zone`）、脱敏区（`redacted_zone`）与审计区（`audit_zone`），如代码清单P09-9 所示。

```python
def build_isolation_plan() -> dict:
    return {
        "zones": [
            {"zone_name": "raw_zone", "store": "encrypted object storage",
             "access": ["privacy_admin"]},
            {"zone_name": "quarantine_zone", "store": "isolated secure bucket",
             "access": ["privacy_admin", "incident_responder"]},
            {"zone_name": "redacted_zone", "store": "analytics warehouse",
             "access": ["data_processor", "analyst"]},
            {"zone_name": "audit_zone", "store": "security log store",
             "access": ["auditor", "privacy_admin"]},
        ],
        "deid_flow": [
            "ingest raw restricted records",
            "classify and detect PII",
            "write restricted originals to raw_zone",
            "redact identifiers and emit sanitized records to redacted_zone",
            "quarantine flagged export attempts and emit audit alerts",
        ],
    }
```

*代码清单P09-9：四类存储分区与隔离流转方案*

### 11.1 分区模型的工程作用

分区模型将“访问角色权限”与“数据存储位置”强绑定，使权限边界不再停留在口头或文档声明层面，而是具体化为存储对象、网络隔离域、工作流流向与角色白名单的组合。在本地参考演示中，各分区产物统一落盘在 `data/processed/` 目录下以便审阅；部署至生产环境时，这四个逻辑区应映射至相互独立的加密存储桶、数据仓库模式与只追加（append-only）安全日志库。

### 11.2 隔离区（`quarantine_zone`）的关键作用

许多基础数据管道仅设置原始区与脱敏区，缺少独立的隔离区。当系统监测到异常访问、未审批导出请求或未知高敏数据源时，就会陷入“放行则扩大风险、直接删除则毁灭证据”的两难境地。

引入 `quarantine_zone` 可同时满足四项运营需求：

* 及时阻断敏感数据向下游分析或训练集群扩散；
* 为事故响应人员（`incident_responder`）保留完整调查现场；
* 维系合规调查所需的原始证据链；
* 为例外审批流程提供明确的暂存落点。

### 11.3 隔离执行结果的一致性

执行流水线后生成的统计指标显示，7 条被分类为 `restricted` 的记录全部写入 `quarantine_records.jsonl`（共 7 条隔离记录）。这一一对一映射证明分类规则与隔离路由在代码层面保持严格一致，避免了策略声明与执行动作脱节。图P09-8 展示了四类存储分区的路由流向及对应角色访问边界。

![图 P09-8：存储分区与角色访问边界图](../../images/part14/p09/Liu-Project09-Fig08.svg)
*图 P09-8：存储分区与角色访问边界图*

---

## 12. 审计与告警：行为证据链

仅能批量处理数据的管道尚不足以支撑合规治理。风险暴露的高发时刻往往出现在常规处理之外——例如低权限角色越权读取原始存储或未经审批批量导出数据。为此，P09 将审计日志（`audit_log.jsonl`）与访问告警（`access_alerts.jsonl`）作为独立产物纳入主流程，以留存可追溯的行为证据链。

### 12.1 告警事件的结构化建模

`src/run_privacy_pipeline.py` 中的 `build_alerts()` 构造了两条典型安全告警，如代码清单P09-10 所示。

```python
def build_alerts() -> list[dict]:
    return [
        {
            "alert_id": "alert_priv_001",
            "severity": "high",
            "actor": "analyst",
            "reason": "unauthorized raw zone access attempt",
            "status": "resolved",
        },
        {
            "alert_id": "alert_priv_002",
            "severity": "medium",
            "actor": "data_processor",
            "reason": "restricted export requested without approval",
            "status": "resolved",
        },
    ]
```

*代码清单P09-10：越权访问与违规导出告警构造逻辑*

这两条模拟告警分别对应隐私治理中最具代表性的两类高风险越界行为：分析角色（`analyst`）尝试越权读取原始区，以及数据处理角色（`data_processor`）在缺乏审批的情况下请求导出受限数据。

### 12.2 审计日志与实时告警的互补关系

告警面向实时拦截与值守响应，用于及时暴露异常动作；审计日志（`build_audit_log()` 生成的 5 条操作事件 `audit_001` 至 `audit_005`）面向事后取证与合规审查，用于完整还原“操作主体、动作类型与目标分区”的时间线。二者互为补充，缺少任何一环都会导致治理证据链断裂。需要说明的是，P09 脚本中的告警与审计记录为确定性模拟事件，旨在固定数据契约与校验接口；生产系统应将其接入真实身份认证网关与安全信息与事件管理（Security Information and Event Management，SIEM）平台。

### 12.3 当前审计与告警指标解读

评估输出 `data/reports/p9_metrics.json` 显示，当前基线包含 2 条告警、告警解决率 100% 及 5 条审计事件。这表明流水线的交付范畴已涵盖安全运营与行为留痕语义，而不仅限于输出静态脱敏文件。图P09-9 展示了风险事件触发告警、写入审计日志并驱动响应处置的协同关系。

![图 P09-9：告警、审计与事件响应关系图](../../images/part14/p09/Liu-Project09-Fig09.svg)
*图 P09-9：告警、审计与事件响应关系图*

---

## 13. 运行前预检（Preflight）：上线前置校验

许多数据工程项目只关注主处理流程，缺少正式执行前的状态校验。对隐私流水线而言，若缺少运行前预检（preflight），系统极易出现“文件正常落盘，但关键前置控制已失效”的隐蔽故障。

P09 在 `src/simulate_privacy_ops.py` 中首先执行 5 项预检校验，再进入事故模拟阶段。代码清单P09-11 展示了这些校验项的具体构造逻辑。

```python
preflight = {
    "checks": [
        {
            "name": "all records classified",
            "passed": len(classified) > 0
            and all("sensitivity_level" in item for item in classified),
        },
        {
            "name": "restricted records isolated",
            "passed": all(
                item["requires_quarantine"] == (item["sensitivity_level"] == "restricted")
                for item in classified
            ),
        },
        {"name": "alerts wired", "passed": len(alerts) >= 2},
        {"name": "role model present", "passed": len(access_policy["roles"]) >= 5},
        {"name": "privacy tech options documented", "passed": len(tech_options) >= 4},
    ]
}
```

*代码清单P09-11：运行前预检校验项构造逻辑*

### 13.1 预检项设计

这五项检查直接覆盖隐私流水线成立的最低前提条件：

* 分类结果非空且每条记录均具备 `sensitivity_level` 字段；
* `requires_quarantine` 信号与 `restricted` 敏感级别严格对应；
* 访问告警链路已产出至少 2 条有效记录；
* 角色权限模型包含完整的 5 类治理角色；
* 隐私增强技术选项清单非空且覆盖 4 类候选方案。

从失败处理角度看，`src/pipeline_utils.py` 中的 `load_jsonl()` 在目标文件缺失时会返回空列表 `[]`，而 `load_json()` 则会直接抛出 `FileNotFoundError`。预检中的 `len(classified) > 0` 与 `len(alerts) >= 2` 恰好能够拦截上游 JSONL 产物丢失导致的静默空输入风险。

### 13.2 预检通过率结果解读

运行 `src/simulate_privacy_ops.py` 后，生成的 `data/processed/preflight_checklist.json` 与 `data/reports/p9_metrics.json` 均显示预检通过率（`preflight_pass_rate`）为 100%（5/5 项通过）。这确认了在进入事故演练或下游消费前，基础控制面已满足最低前置条件。

### 13.3 预检环节的独立工程价值

将预检独立为前置门禁，体现的是“先验证最低安全前提，再推进高风险处理与发布”的防御性工程习惯，能够将配置缺失与策略偏移拦截在下游消费之前。图P09-10 展示了运行前预检的输入依赖、门禁判断与分支放行流程。

![图 P09-10：运行前预检（preflight）检查流程图](../../images/part14/p09/Liu-Project09-Fig10.svg)
*图 P09-10：运行前预检（preflight）检查流程图*

---

## 14. 事故模拟与事后复盘：异常响应流程

多数技术案例只展示正常执行路径，却回避异常失效路径。在隐私治理领域，体系的可信度很大程度上取决于“发生越权访问或违规导出时，系统能否按既定流程检测、遏制并留痕”。

P09 在 `src/simulate_privacy_ops.py` 中将典型异常场景建模为结构化事故记录（`incident_simulation.json`）：分析师在未获批准的情况下尝试导出受限原始记录，并显式记录检测来源（`detection`）、遏制动作（`containment`）、处置结果（`outcome`）与模拟响应时长（`response_minutes`），如代码清单P09-12 所示。

```python
incident = {
    "incident_id": "privacy_inc_001",
    "scenario": "analyst attempted to export restricted raw records without approval",
    "detection": "access_alerts.jsonl high severity alert",
    "containment": [
        "quarantine the export request",
        "lock the analyst session",
        "require privacy_admin review",
    ],
    "outcome": "resolved with no confirmed external data leak",
    "response_minutes": 24,
}
```

*代码清单P09-12：结构化事故模拟记录构造逻辑*

配套生成的事后复盘文件 `postmortem_report.json` 进一步记录了根因（`root_cause`）、有效控制项（`what_worked`）以及 3 项后续改进措施（`follow_ups`，包括增加分析侧导出前警示提示、为受限导出例外引入双人审批，以及在聚合发布环节增加差分隐私门禁）。

### 14.1 事故场景建模的完整性

上述结构避免了“发生了一起安全事件”这类空泛描述，而是将异常响应拆解为四个可核查阶段：

* 异常通过何种告警源被发现；
* 采取了哪些具体的隔离与锁定措施；
* 为何风险被控制在内部且未确认外泄；
* 复盘后沉淀了哪些可追踪的制度与工程整改项。

### 14.2 演练指标的工程含义

在当前模拟演练中，事故响应时长记录为 24 分钟，事后复盘产出 3 项待跟进改进措施。需要说明的是，该 24 分钟为桌面演练的基准示例值，而非生产环境的服务级别承诺；其工程意义在于将安全运维与复盘行动纳入可量化的评估产物，使后续改进具备审计依据与核查口径。

### 14.3 事故模拟与事后复盘的独立定位

将事故模拟与事后复盘固定为流水线的一等公民产物，清晰划定了隐私流水线与静态抽取—转换—加载（Extract-Transform-Load，ETL）作业的边界：前者除了搬运与转换数据外，还必须承载异常拦截、现场留证与制度迭代能力。图P09-11 展示了风险触发、遏制处置与复盘改进的完整响应流程。

![图 P09-11：事故响应与事后复盘流程图](../../images/part14/p09/Liu-Project09-Fig11.svg)
*图 P09-11：事故响应与事后复盘流程图*

---

## 15. 评估脚本：指标的结构化生成

P09 的评估环节由 `src/evaluate_privacy_pipeline.py` 自动执行。脚本直接读取 `data/processed/` 下的全部上游规格、处理产物与运维记录，计算统一指标并输出 `data/reports/p9_metrics.json` 与可读主报告 `data/reports/p9_report.md`，消除了手工摘录统计数据带来的口径偏差。

### 15.1 从中间产物汇总指标的机制

评估脚本首先加载范围定义、分类策略、访问策略、技术选项、原始/分类/脱敏/隔离四类记录、告警日志、审计日志、预检清单、事故模拟与复盘报告，随后汇总为如代码清单P09-13 所示的指标字典。

```python
resolved_alerts = sum(item["status"] == "resolved" for item in alerts)
metrics = {
    "domain_count": len(scope["example_domains"]),
    "compliance_target_count": len(scope["compliance_targets"]),
    "source_type_count": len(classification["source_types"]),
    "role_count": len(access["roles"]),
    "privacy_tech_count": len(tech_options),
    "raw_record_count": len(raw_records),
    "restricted_record_count": sum(
        item["sensitivity_level"] == "restricted" for item in classified
    ),
    "quarantine_count": len(quarantined),
    "pii_detection_distribution": dict(Counter(
        d["pattern_name"] for item in classified for d in item["pii_detections"]
    )),
    "direct_pii_removed_rate": direct_pii_removed_rate,
    "alert_count": len(alerts),
    "resolved_alert_rate": round(resolved_alerts / max(1, len(alerts)), 4),
    "audit_event_count": len(audit_log),
    "preflight_pass_rate": round(
        preflight["passed_checks"] / max(1, preflight["total_checks"]), 4
    ),
    "incident_response_minutes": incident["response_minutes"],
    "postmortem_follow_up_count": len(postmortem["follow_ups"]),
}
```

*代码清单P09-13：面向产物汇总的治理指标计算逻辑*

### 15.2 `has_direct_pii()` 的结果复核作用与范围边界

评估脚本并未止步于统计文件行数，而是通过 `has_direct_pii()` 重新对 `redacted_records.jsonl` 中每条记录的 `payload` 执行五类正则表达式扫描，计算 `direct_pii_removed_rate`，从而直接验证脱敏动作是否达成既定规则目标。

同时，在解读该指标时必须明确两项重要边界：其一，`direct_pii_removed_rate = 1.0`（100%）仅表示**脱敏后 `payload` 文本中不再命中预定义的 5 类直接标识符正则**，并不意味着自由文本姓名（如 `John Lee`、`Marta Chen`）或准标识符已完全清除；其二，`has_direct_pii()` 仅扫描 `payload` 字段，未检查记录中的其他元数据键（例如演示型原型保留的 `pii_detections`），因此生产级校验器应对整条序列化 JSON 对象执行全字段泄露扫描。

### 15.3 当前关键指标

基于配套脚本生成的 `data/reports/p9_metrics.json` 与 `data/reports/p9_report.md`，当前基线指标涵盖：3 个场景域、4 个合规目标、4 类数据源、5 类访问角色、4 类隐私技术选项；8 条原始记录中有 7 条归为 `restricted` 且全部 7 条进入隔离；5 类规则共检出 13 处 PII（`email=5`、`phone=3`、`patient_id=2`、`bank_account=2`、`ssn=1`）；规则覆盖范围内的 `direct_pii_removed_rate` 为 100%；预检通过率 100%；模拟告警 2 条且解决率 100%；审计事件 5 条；模拟事故响应时长 24 分钟，复盘改进项 3 条。

这组指标反映出 P09 的设计重心在于验证治理链路的完整性与各阶段口径的一致性，而非追求大样本吞吐量。

---

## 16. 代码—产物映射：脚本与交付物对应关系

清晰的项目文档应明确交代每个脚本的职责、输出产物与下游消费方。在 `code/zh/project_9_privacy_pipeline/src/` 下，除共享读写与哈希工具模块 `pipeline_utils.py` 外，五个可执行主脚本按以下顺序串联：

1. `src/build_privacy_specs.py`：生成合规范围、分类策略、访问策略与隐私技术选项四类规格文件；
2. `src/run_privacy_pipeline.py`：构造原始合成记录，执行分类、PII 检测、脱敏、隔离、审计与告警生成，并输出处理摘要；
3. `src/simulate_privacy_ops.py`：执行运行前预检，生成事故模拟、事后复盘与运维摘要；
4. `src/evaluate_privacy_pipeline.py`：汇总全部中间产物，计算指标并生成 `p9_metrics.json` 与 `p9_report.md`；
5. `src/run_p9_checks.py`：执行命令级与产物级自动化检查，输出测试结果 JSON 与验收报告。

### 16.1 分层映射的结构价值

按“规格定义 -> 数据处理 -> 安全运维 -> 指标评估 -> 自动验收”拆分为独立脚本，使每一阶段都具备明确的磁盘契约（JSON/JSONL 文件）。任何环节出现异常时，排查人员均可通过核查中间产物快速定位责任边界，而不必在单一巨型脚本中逐行调试。

### 16.2 交付物列表的作用

项目 `README.md` 列出的 18 项核心交付物按目录清晰分层：

* 位于 `data/processed/` 下的 14 项核心治理与处理产物：`compliance_scope.json`、`classification_policy.json`、`access_policy.json`、`privacy_tech_options.json`、`raw_sensitive_records.jsonl`、`classified_records.jsonl`、`redacted_records.jsonl`、`quarantine_records.jsonl`、`audit_log.jsonl`、`access_alerts.jsonl`、`isolation_plan.json`、`preflight_checklist.json`、`incident_simulation.json`、`postmortem_report.json`（此外，流水线与运维脚本还会额外写出两份运行摘要 `privacy_pipeline_summary.json` 与 `ops_summary.json`）；
* 位于 `data/reports/` 下的 4 项评估与验收报告：`p9_report.md`、`p9_metrics.json`、`p9_test_results.json`、`p9_test_report.md`。

明确交付物清单的意义在于将项目完成标准固化为一套可审阅、可归档、可机器核验的文件资产，而非停留在临时交互式 Notebook 的屏幕输出。

---

## 17. 检查脚本：代码、产物与报告的一致性

工程交付不能仅凭“脚本运行未报错”自证完成。P09 通过 `src/run_p9_checks.py` 将代码语法、评估重跑与产物一致性固化为自动化检查程序。

### 17.1 两类自动化检查项

`src/run_p9_checks.py` 包含两类共 13 项检查：

* **命令级检查（2 项）**：对 `src/*.py` 全部源码执行 `python -m py_compile` 语法编译检查，并重新执行 `src/evaluate_privacy_pipeline.py` 以验证评估脚本可重复运行；
* **数据与产物级检查（11 项）**：依次核验 13 份必需处理产物是否存在、角色数（>=5）与存储分区数（>=4）是否完整、全部原始记录是否均完成分类、所有 `restricted` 记录是否均已隔离、`redacted_records.jsonl` 的 `payload` 是否清除 5 类正则直接 PII、5 类 PII 规则是否齐全、告警（>=2）与审计事件（>=5）是否存在、告警是否全部处于 `resolved` 状态、4 类隐私技术选项是否齐全、预检是否全部通过，以及事故响应时长（<=30 分钟）与复盘后续项（>=3）是否达标。

在完整执行前四步脚本后运行 `run_p9_checks.py`，`data/reports/p9_test_report.md` 显示 13/13 项检查全部通过，总体状态为 `PASS`。需要提醒一项持续集成（CI）适配细节：当前示例脚本将结果写入 `p9_test_results.json` 后默认以退出码 `0` 结束，在接入企业级发布流水线时，应显式断言 `overall_passed is True` 并在失败时返回非零退出码（或通过仓库统一冒烟测试脚本 `scripts/run_all_project_smoke_tests.py --project P9 --full` 触发门禁阻断）。

### 17.2 自动化验收的结构定位

与项目二（P02）强调“代码、产物、统计与报告相互印证”的工程规范一脉相承，P09 在隐私治理场景中延续了相同的交付标准：

> 数据工程案例不能仅依赖文字描述自证合规与完整，而应以可重复执行的检查脚本作为客观验收器。

### 17.3 最小验收脚本的模板价值

许多团队意识到需要建立自动化验收，却常苦于缺少简洁可复用的起步结构。P09 提供的最小检查框架涵盖六个基础维度，可直接作为其他治理项目的起步模板：

* 源码可编译；
* 评估可重跑；
* 必选产物齐全；
* 关键字段与策略非空；
* 指标口径可计算；
* 上下游记录数量与控制状态保持一致。

---

## 18. 指标解读：端到端完整性作为核心信号

就数据规模而言，P09 非常克制，仅有 8 条合成原始记录，远不及生产级数据量。但该案例仍具备独立剖析价值，原因在于它清晰呈现了隐私治理工程所需的**端到端完整性**。

### 18.1 端到端完整性的构成要素

在 P09 中，端到端完整性体现为七个环节环环相扣、无一缺位：

* 显式的合规目标与场景边界；
* 数据源与内容联合驱动的敏感分级与控制信号；
* 差异化脱敏与受限记录隔离路由；
* 结构化的访问告警与行为审计日志；
* 运行前预检与越权导出事故演练；
* 自动汇总的评估指标与自动化检查脚本；
* 可归档的验收报告与测试结果文件。

### 18.2 端到端完整性与吞吐量的区别

在方案验证与原型迭代阶段，体量精简但结构完整的演示型原型，往往比规模庞大但边界模糊的系统更具复用价值。跨项目可迁移的核心资产通常是分层架构、字段契约、控制逻辑、失败处理策略与验收模式，而非单次批处理的吞吐数字。

### 18.3 当前阶段判断

综合架构与边界来看，P09 定位于一套隐私治理运行模型的最小可复现样板。同时，本章也如实披露了其在样本代表性、无盐哈希局限、非正则 PII 覆盖及跨系统权限联动方面的不足。明确“已验证什么、尚未实现什么”，有助于读者在迁移至生产环境时准确规划补强工作量。

---

## 19. 与项目二（P02）的对照：监督资产与控制资产

将项目九（P09）与项目二（P02，垂直领域专家监督微调——法律）并置对照，能够清晰揭示大模型数据工程中两类典型项目在工程骨架上的共性与产物形态上的分工。

### 19.1 相同点：均强调端到端工程验证

项目二（P02）围绕法律领域监督微调（Supervised Fine-Tuning，SFT）数据工厂展开，沿着种子知识清洗、任务模板设计、样本合成、质量保障（Quality Assurance，QA）、偏好增强、训练封装到自动化验收逐层推进。P09 虽不涉及模型微调样本生产，但遵循完全一致的三段式工程组织原则：

* 先固化规格与数据边界；
* 再执行结构化的主处理流水线；
* 最后通过统一指标与自动化脚本完成验收。

### 19.2 不同点：一个核心是监督资产，一个核心是控制资产

两者的核心交付物指向不同的工程目标：

* 项目二（P02）的核心产出是面向模型训练的**监督资产**（指令样本、偏好对与 QA 审核记录）；
* 项目九（P09）的核心产出是面向合规与风控的**控制资产**（隐私规格、分类与脱敏结果、隔离记录、审计告警证据、演练复盘文档与验收报告）。

简言之：

* P02 聚焦“模型应该学习什么知识与行为风格”；
* P09 聚焦“敏感数据进入训练或分析平台之前应如何受控流转”。

### 19.3 对照分析的价值

两类项目的对照共同勾勒出行业大模型数据工程的完整能力图谱：高质量的模型交付不仅依赖训练数据构造与推理优化，同样依赖数据进入系统前的入库治理、权限隔离与合规留痕能力。

---

## 20. 后续扩展：走向更真实的工程系统

从当前演示型原型迈向企业级生产系统，主要存在四条清晰的演进路径：扩展高风险业务场景、深化多层识别与密码学隐私技术、实现动态权限控制，以及将文件级交付升级为服务级治理与持续演练。

### 20.1 从规则检测扩展到多层识别

面向复杂自然语言与多模态语料，单一正则表达式层可扩展为四级联动识别架构：

* 词典与正则表达式层（覆盖格式规范的结构化标识）；
* 上下文分类层（结合语境判断字段敏感度，降低误报）；
* 命名实体识别（Named Entity Recognition，NER）与实体归一化层（补齐人名、机构名、地址等自由文本 PII）；
* 组合风险判定层（针对准标识符叠加产生的重识别风险触发升级隔离）。

### 20.2 从静态策略扩展到动态治理

当前 `access_policy.json` 属于静态角色策略描述。面向生产环境可进一步引入：

* 基于任务工单与时效的临时最小授权；
* 面向受限数据导出的双人审批流；
* 批量导出速率限制与记录数阈值控制；
* 结合用户行为基线的异常访问实时检测。

### 20.3 从文件级交付扩展到服务级控制

当前交付物以本地 JSON/JSONL 文件与 Markdown 报告为主。下一阶段可将策略管理升级为独立策略服务、将审计日志接入实时流式安全平台、将例外审批接入工单系统，使 P09 从离线脚本样板演进为持续在线的平台控制面。

### 20.4 从桌面事故演练扩展到持续对抗演练

可将单次静态事故模拟扩展为季度桌面演练、自动化故障注入以及红蓝对抗式越权审计，以检验监控、隔离与响应链路在高压场景下的实际韧性。

---

## 21. 最小可复现运行链：完整案例的执行顺序

本项目配套代码位于 `code/zh/project_9_privacy_pipeline/`，提供 `environment.yml`（声明 `p9-privacy` 环境与 `python=3.12`、`pip`）及锁定快照 `environment.lock.yml`。六个核心源码脚本全部基于 Python 3.12 标准库实现，无外部网络或 GPU 依赖。代码清单P09-14 给出了从仓库根目录出发的端到端复现命令。

```bash
cd code/zh/project_9_privacy_pipeline
# 首次运行可先创建环境：conda env create -f environment.yml
conda activate p9-privacy

python src/build_privacy_specs.py
python src/run_privacy_pipeline.py
python src/simulate_privacy_ops.py
python src/evaluate_privacy_pipeline.py
python src/run_p9_checks.py
```

*代码清单P09-14：P09 最小可复现端到端执行命令*

这五个脚本按强依赖顺序依次完成：

1. 生成四类隐私规格与策略文件；
2. 构造合成样本并执行分类、检测、脱敏、隔离、审计与告警；
3. 执行运行前预检，生成事故模拟与事后复盘记录；
4. 汇总所有中间产物，输出 `data/reports/p9_metrics.json` 与 `data/reports/p9_report.md`；
5. 运行 13 项命令级与产物级校验，生成 `data/reports/p9_test_results.json` 与 `data/reports/p9_test_report.md`（预期总体状态为 `PASS`，通过数 `13/13`）。

在故障排查方面，若跳过前序步骤直接执行下游脚本，读取上游 JSON 规格文件时会立即抛出 `FileNotFoundError`，而缺失 JSONL 产物则会在预检或检查脚本的记录数断言中暴露。除手动分步执行外，读者还可在仓库根目录运行统一冒烟检查 `python scripts/run_all_project_smoke_tests.py --project P9`（或追加 `--full` 触发产物级全量校验），并在 `smoke_reports/` 中查看失败命令与标准错误输出；如需对照完整源码阅读，可直接打开配套 Notebook `code/zh/ipynb/p09_project_9_privacy_pipeline_full_pipeline.ipynb`。

### 21.1 显式运行链与冒烟复现的价值

将环境准备、顺序执行与自动化冒烟验证集中收束为可执行清单，把全章的架构论述转化为读者可在本地数秒内验证的确定性流程。图P09-12 汇总了五个主脚本之间的输入输出依赖与执行时序。

![图 P09-12：P09 最小可复现运行链图](../../images/part14/p09/Liu-Project09-Fig12.svg)
*图 P09-12：P09 最小可复现运行链图*

---

## 22. 方法复盘：P09 展示的系统能力

从表面规模看，P09 是一个仅包含 8 条合成记录的轻量案例；但从工程结构看，它完整呈现了训练前隐私治理流水线应具备的五项核心能力：

* 以规格与边界定义作为流水线起点，将合规目标与角色权限前置固化；
* 将分类、去标识化、分区隔离、访问告警与行为审计串联为统一控制链；
* 将运行前预检、事故模拟与事后复盘纳入项目主流程，覆盖异常处理视角；
* 通过自动化评估与检查脚本输出可机器核验的指标、主报告与测试报告；
* 在零真实个人数据暴露的前提下，以最小可复现结构讲清隐私数据工程的组织范式。

由此可见，本章的工程价值在于示范：

> 一个面向大模型训练前的数据治理项目，如何被系统化设计为可解释、可复现、可验收的工程流水线。

---

## 专题：隐私流水线的运行手册视角

隐私保护项目进入交付尾声时，最容易缺位的往往是面向日常值守的**运行手册（runbook）视角**——即系统投入常规运行后，值守团队应按何种顺序巡检、在何种阈值下触发阻断、由谁受理与回收例外请求。补齐运行手册，流水线才能从离线脚本集合转化为可持续运转的治理系统。

### 一、日常运行应先看什么

对于 P09 这类入库前隐私流水线，日常巡检应优先核查五项前置健康信号，再审视汇总统计指标：

* 新接入批次的全部记录是否均已完成敏感级别判定；
* `restricted` 与 `redacted` 产物是否严格按分区路由落盘，且脱敏区未夹带原始检测明文；
* 抽检样本中是否出现既有规则未能识别的直接或间接 PII；
* 最近批次运行中是否出现访问告警激增或预检失败；
* 审计日志是否连续、完整生成且无截断丢失。

上述前置信号能够在数据泄露或合规事故扩大之前及早暴露流程偏移。由于高敏数据一旦进入下游模型训练或外部应用后，事后清理与撤回成本极高，前置巡检尤为关键。

### 二、例外处理必须有明确入口

隐私治理中风险极高的情形之一，是临时例外请求长期依赖私下口头沟通。缺乏制度化入口会使团队难以区分“经评估的合理例外”与“未经授权的规则绕过”。规范的运行手册至少应明确以下五点：

* 允许申请临时例外的具体业务前提；
* 有权发起例外申请的角色范围；
* 具备审批权限的安全或合规责任人；
* 例外授权的有效时间窗口与限定用途范围；
* 例外到期后的权限自动回收机制与补充审计留痕。

将这些规则写入运行手册，既能统一操作口径，也能在高压交付周期中通过制度化流程明确责任边界，避免将系统级合规风险转嫁给个别执行人员。

### 三、事故处置要围绕证据链展开

发生隐私相关异常时，应急响应的首要任务是快速固定现场并还原完整证据链。依托 P09 已定义的预检清单、告警记录、审计日志、事故记录与复盘对象，运行手册应明确标准的四步处置顺序：

* 第一步，立即冻结受影响的数据版本、导出任务或越权访问会话；
* 第二步，核定受影响记录范围及涉及的存储分区；
* 第三步，提取并封存对应时间窗口内的审计日志、告警明细与处理流水；
* 第四步，组织事故复盘评审，形成可追踪的根因分析与工程整改清单。

在隐私事故处置中，执行顺序的严谨性直接决定风险能否受控。先冻结再取证、再定界再复盘，能够有效遏制二次扩散。

---

## 专题：隐私治理的指标与长期演进

尽管 P09 仅使用极小样本，但其指标体系已经足以引出一个更长远的问题：隐私治理应如何被持续度量。缺少稳定量化的指标，团队容易将隐私工作简化为“尽量不出事故”；成熟的隐私流水线则应具备持续量化、跨版本对比与定向改进的能力。

### 一、指标不应只看检测命中数

许多团队度量隐私效果时，首先统计“本批次共识别出多少条敏感字段”。该指标虽具参考价值，但单独解读容易失真——命中数上升既可能源于识别规则增强，也可能仅仅因为输入语料本身风险升高。更具诊断价值的指标组合应包括：

* 记录敏感分级覆盖率；
* 受限数据隔离路由准确率；
* 人工抽检发现的脱敏数据直接与间接标识符残留率；
* 运行前预检失败率及失败原因分布；
* 异常事件从发现到完成遏制的平均响应时长。

将这些过程与结果指标联合监控，才能客观评估治理系统的运行状态。

### 二、隐私系统更适合看“控制有效率”

从治理视角出发，隐私流水线更核心的度量维度是**控制有效率**——即系统设计的各项控制门禁中，有多少比例在关键节点按预期拦截了风险。

具体可核查以下问题：

* 高风险记录是否按策略全部路由至 `raw_zone` 与隔离待审流程；
* 规则与模型覆盖范围内的敏感标识符是否在 `redacted_zone` 产物及关联元数据中被彻底清除；
* 运行前预检在输入缺失或策略错配时是否有效阻断了后续发布任务；
* 高危告警是否及时触达值守人员并产生处置记录；
* 事后复盘形成的改进项是否按期转化为代码变更或门禁规则。

若上述控制点仅停留在制度文档而未在运行日志中得到印证，治理体系便难以抵御实际风险。

### 三、长期演进会从规则走向组合治理

P09 以确定性规则、结构化策略与运维演练为核心，适合作为最小可复现起点。随着数据规模与业务复杂度上升，隐私治理通常会演进为多层协同的**组合治理**体系：

* 词典与正则检测提供低延迟、高可解释的底线防护；
* 上下文分类与 NER 模型识别规则难以覆盖的非结构化敏感实体与隐含风险；
* 动态权限、令牌库与分级审批流约束高敏访问与数据导出；
* 审计日志、全字段泄露扫描与事故复盘支撑事后取证和持续改进；
* 定期预检与演练节奏使隐私治理成为持续运转的日常机制。

当这五类能力协同运转时，隐私流水线便从单纯的字符替换脚本成长为覆盖训练前治理、应用前风控与组织权责划分的综合工程体系。

---

## 专题：数据主体请求与跨系统清理链路

在真实业务组织中，隐私流水线还需应对一类技术演示常忽略的高频合规场景——**数据主体请求（Data Subject Request，DSR）**，包括删除权、更正权、限制处理权及访问说明请求。一旦敏感记录流经训练前后的多个系统环节，主体请求就演变为跨系统清理与溯源链路问题。

### 一、数据主体请求的核心难点在于下游传播

在单一关系型数据库中删除一条记录相对直接；但在大模型数据工程体系中，同一条敏感记录可能已扩散至多个下游环节：

* 原始接入与归档区；
* 受限处理与隔离区；
* 脱敏分析副本与特征表；
* 人工标注或离线评测样本集；
* 审计留痕与历史事故记录（通常需结合法定时限与最小化脱敏权衡保留边界）。

因此，处理主体请求的工程难点在于精确查明“该记录传播到了哪些下游数据集与派生版本”。此外，若敏感数据已参与模型参数训练，常规数据行删除无法直接抹除模型权重中的潜在记忆，必须借助上游数据版本重建或合规审查机制协同处置。P09 前置强调分区管理、审计记录与结构化处理流水，正是为后续的删除传播追踪与核查奠定基础。

### 二、跨系统清理需要数据谱系与责任机制并重

一旦受理数据主体请求，团队必须同时具备两类基础能力：

* **数据谱系（Lineage，工程中也称数据血缘）能力**：准确追踪目标记录曾流经哪些脚本版本、写入了哪些存储分区以及派生出哪些训练或评测产物；
* **权责分工能力**：清晰界定各环节由谁负责版本冻结、谁执行分区清理、谁复核残留情况，以及谁向数据主体出具正式反馈。

缺少责任分工，仅有谱系图无法推动实际清理；缺少数据谱系，责任人即便愿意响应也难以确认清理范围与深度。唯有将可查询的数据谱系与明确的跨角色权责绑定，跨系统清理链路才能具备可执行性与可审计性。

## 本章小结

本章以“隐私保护数据流水线”为核心案例，系统展示了如何将隐私规格定义、PII 检测、风险分类、差异化脱敏、分区隔离、审计告警、运行前预检、事故复盘与自动化检查整合为一条可复核的治理流水线。通过将任务目标、数据边界、架构决策、样本 schema、失败处理、验收指标与配套复现资源统一编排，本项目示范了训练前隐私治理的完整工程组织方式。

读者在复用本案例时，务必严守其适用边界：以确定性规则与合成样本验证治理链路，不替代正式法律意见、DPIA 或生产级隐私平台；非生产示例代码中的无盐 SHA-256 哈希、仅针对 5 类正则的 `payload` 扫描以及原型中保留的 `pii_detections` 明文字段，在进入生产环境前均需按本章提示完成安全加固。面对更大规模、更高风险或受更强监管约束的业务场景时，团队应重新核查数据来源许可、访问权限状态、人工复核比例、运行成本及失败回滚方案。

作为第十四篇的实战项目之一，本章对应前文数据治理与合规方法论在工程层面的综合验证。读者可将本案例与第十三篇的数据配方设计、前文的平台治理章节以及附录B的合规与上线检查清单配合使用，建立从方法理解到工程交付的完整实践路径。

## 参考文献

European Union (2016) Regulation (EU) 2016/679: General Data Protection Regulation. https://eur-lex.europa.eu/eli/reg/2016/679/oj.

NIST (2020) NIST Privacy Framework: A Tool for Improving Privacy through Enterprise Risk Management, Version 1.0. https://doi.org/10.6028/nist.cswp.10.

Dwork C, Roth A (2014) The Algorithmic Foundations of Differential Privacy. Foundations and Trends in Theoretical Computer Science. https://doi.org/10.1561/9781601988195.

Kairouz P, McMahan H B, Avent B, Bellet A, Bennis M, Bhagoji A N, et al. (2021) Advances and Open Problems in Federated Learning. Foundations and Trends in Machine Learning. https://doi.org/10.1561/2200000083.

OWASP Foundation (2025) OWASP Top 10 for Large Language Model Applications. https://genai.owasp.org/llm-top-10/.
