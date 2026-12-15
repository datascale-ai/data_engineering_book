# 第6章：分词、序列化与高效加载

<div class="chapter-authors">王柯；于璠；於俊</div>

## 摘要

本章讨论清洗后的文本如何被转换为可供大模型高效训练的输入管道，覆盖分词器设计、数据格式选择、序列 Packing、多源混采、DataLoader 配置、缓存策略和分布式读取。章节首先通过匿名化复合案例说明输入输出（input/output，I/O）瓶颈如何导致图形处理器（GPU）空转和训练成本浪费，随后比较字节对编码（Byte Pair Encoding，BPE）、WordPiece 与 SentencePiece 的工程特性，并分析词表大小、领域词表扩充和多语言平衡对训练效率与能力分布的影响。序列化部分比较 JSON Lines（JSONL）、Parquet、Arrow、Mosaic Data Shard（MDS）、WebDataset 与内存映射文件（memmap）等格式，强调离线分词和二进制 shard 对吞吐的作用。后半章进一步讨论 Packing、温度采样、课程学习和 Smoke Test，并给出多节点读取的 rank-aware 配置，分析不同预训练规模下输入管道的稳定性、可诊断性与成本约束。

## 关键词

分词；Tokenizer；序列化；DataLoader；MDS；Packing；数据混采；吞吐诊断

## 本章内容

- BPE、WordPiece 和 SentencePiece 在大模型输入管道中的工程取舍。
- 词表大小、领域词表扩充和多语言采样对模型训练的影响。
- 预训练规模与数据格式、shard 策略及离线分词方案之间的关系。
- Smoke Test、GPU 利用率、I/O 监控和 Profiler 在输入瓶颈定位中的作用。
- 多节点分布式读取中的重复读取、NFS 瓶颈和全局 shuffle 失效问题。

## 问题背景：输入管道吞吐不足导致的训练停顿

以下为匿名化复合案例，用于说明输入管道瓶颈的排查路径；其中吞吐和利用率应在目标集群上压测，不应跨项目复用。某团队在启动中等规模基座模型预训练时，训练早期出现异常：`nvidia-smi` 显示 GPU 利用率长期低于项目基线。初步排查认为是模型配置问题，直到工程师打开 `iostat`、DataLoader wait time 和 profiler 监控，才发现磁盘 I/O 与在线分词成为瓶颈，DataLoader 追不上 GPU 的消费速度。

排查结果显示，团队将清洗后的语料存放在普通磁盘阵列上，每个 shard 均为压缩的 `.jsonl.gz` 文件，DataLoader 需要在运行时解压和分词，导致 CPU 和磁盘同时成为瓶颈。团队暂停训练，对数据进行离线分词并序列化为 Mosaic Data Shard（MDS）格式；迁移到更高吞吐的存储介质后，GPU 利用率恢复到项目基线区间。

这类事故的代价应按真实集群单价、暂停策略、排队时间和重处理成本重新核算。更重要的是，它完全可以在训练启动前的 Smoke Test 阶段被发现。

该案例说明，数据输入管道连接清洗结果与训练系统，其效率直接影响加速器利用率和训练成本。职责边界不清时，该环节容易同时脱离数据工程监控和训练系统调优范围，因此应在训练启动前设置独立的吞吐验收与故障归因指标。

---

## 6.1 为什么输入管道决定训练上限

### 6.1.1 GPU 空转的隐性成本

在大规模预训练场景下，GPU 集群的租用成本通常以小时计，且价格会因地区、供应商、实例规格和采购协议大幅波动。在这种成本结构下，"GPU 利用率"不再只是一个性能指标，而是直接换算为财务损耗的经济指标：任何由数据等待造成的低利用率，都会拉长达到同等有效训练 Token 所需的时间。

更精确的指标是 **Model FLOPS Utilization，MFU**。MFU 受模型结构、并行策略、通信拓扑、batch size、混合精度和 kernel 实现共同影响，不能用单一阈值判断好坏。如果 MFU 或 GPU utilization 长期低于项目历史基线，就需要同时排查 DataLoader wait time、存储吞吐、网络读取和在线预处理。

### 6.1.2 从数据格式到 GPU 的全链路延迟拆解

数据从磁盘到 GPU 显存，需要经历以下环节，每个环节都可能成为瓶颈：

**磁盘读取**：从 HDD/SSD/网络存储（NFS/S3）读取 shard 文件的原始字节。不同介质与云厂商对象存储的吞吐差异很大，实际速度还会受到并发数、文件大小、网络拓扑和缓存命中率影响。因此，训练前应在目标集群上用与生产 shard 相同的文件格式做压测，而不是直接套用通用带宽数字。

**解压与反序列化**：如果数据以 `.gz` 或 `.zst` 压缩格式存储，需要 CPU 解压；如果存储为 `.jsonl` 等文本格式，还需要 JSON 解析。这两步都是计算密集型的 CPU 操作，在 DataLoader 的 worker 进程中占用大量时间。

**在线分词（如果未离线分词）**：在 DataLoader 时实时对文本进行分词，是最耗 CPU 的操作之一。`tiktoken` 或 SentencePiece 的单条文本处理耗时取决于字符串长度、语言分布、词表大小、CPU 型号和 worker 并发数；在高吞吐训练中，它足以成为显著瓶颈，必须通过 profiler 而不是经验数字确认。

**CPU 到 GPU 传输（PCIe/NVLink）**：将组装好的 tensor batch 从 CPU 内存传输到 GPU 显存。总线规格给出的峰值带宽通常高于训练中的有效吞吐；不合理的 tensor 布局（非连续内存）、同步拷贝和 worker 调度都会导致实际传输效率大幅下降。

理解这条链路，是做出正确优化决策的前提。

---

## 6.2 分词、序列化与数据格式权衡

### 6.2.1 分词算法：三大流派的工程选型

分词（Tokenization）是训练输入管道的起点，也是迁移成本较高的关键环节。一旦词表和分词模型确定，更换分词器通常需要重新处理训练数据，并调整模型嵌入层、输出层及特殊 Token 契约。因此，正式开展大规模分词前，需要冻结并验证分词器版本与接口。

目前主流大模型采用的分词算法以三种为主：

**BPE（Byte Pair Encoding）** (Sennrich et al. 2016) 是常见的子词算法。GPT-2 等公开模型采用了字节级 BPE，部分后续 GPT 模型的具体分词器可依据公开接口和模型文档确认，不应仅凭模型系列名称推断其完整实现。BPE 的核心思想是从字符、字节或预分词单元出发，反复合并满足训练准则的相邻 Token 对。

代码清单6-1展示了 BPE 合并过程的简化伪代码。


```python
# BPE 合并原理伪代码
def bpe_train(corpus, num_merges):
    vocab = get_initial_characters(corpus)
    for _ in range(num_merges):
        pairs = get_stats(vocab)  # 统计所有相邻 token 对的频率
        best = max(pairs, key=pairs.get) # 选出频率最高的一对
        vocab = merge_vocab(best, vocab) # 将其合并为一个新的 token
    return vocab
```

*代码清单6-1：BPE 合并过程简化伪代码*

该片段用于解释合并思想，非生产级 tokenizer 训练实现。注：传统 BPE 不感知词素边界；2025 年 MorphBPE (Asgari et al. 2025) 探索通过约束合并规则不跨越词素边界，改善形态丰富语言上的分词效率与训练表现。

BPE 的字节级变体（Byte-level BPE，如 GPT-2 的 tiktoken）通过将原始字节而非 Unicode 字符作为起始单元，显著降低了 `<UNK>` 式未登录词风险，被 LLaMA 2/3、Mistral 等模型广泛采用。

**WordPiece** 是 BERT 的分词方案，与 BPE 较为相似，但合并标准并非绝对频率，而是**基于语言模型的最大似然估计（Likelihood）**。WordPiece 在合并 $A$ 和 $B$ 时，考察的是 $\frac{P(AB)}{P(A)P(B)}$ 的得分（类似互信息）。这意味着如果 $A$ 和 $B$ 各自单独出现的概率较低，但它们一起出现的概率较高，WordPiece 会倾向于将它们合并。

**OOV（Out-of-Vocabulary）危机与未登录词问题**：
在传统的基于词级（Word-level）的旧时代分词器中，如果遇到未被记录在词表中的生僻字或罕见词，模型通常会抛出一个代表未知的 `<UNK>`（Out-of-Vocabulary）占位符。这在医学、法律等专业领域风险很高：一段含有复杂化学式的文本可能被大量 `<UNK>` 稀释。而 BPE 和 WordPiece 这种基于 Subword 的方案，在遇到未见过的单词时，会继续向下拆分为更基础的子词甚至单字母/单字节。字节级方案还可以退化到字节表示，从而减少信息被 `<UNK>` 直接替代的情况；代价是序列长度可能明显增加，且稀有字节片段的语义学习仍需要足够样本支持。

**SentencePiece（Unigram）** (Kudo and Richardson 2018) 则是 Google 推广的方案，它不走“从小到大合并”的路线，而是“从大到小裁剪”。Unigram 从超大基础词表出发，逐步计算并删除对整体语料似然度下降最小的 Token。它对中文、日文等无显式词边界的语言更为友好。

对于中文大模型，推荐以 **Byte-level BPE**（tiktoken 实现）为基础方案，词表大小建议在 **64K-100K** 之间——这一区间在中文字符覆盖率（中文汉字约 5 万字，基础常用字约 3500 字）和嵌入矩阵参数量之间取得了合理平衡。词表过小（32K）会导致大量中文汉字被切分为字节级别的多个 Token，严重增加序列长度；词表过大（200K+）则会使嵌入矩阵参数量过于庞大，影响训练效率。

代码清单6-2展示了使用 `tiktoken` 进行离线批量分词的示意实现。


```python
# 使用 tiktoken 进行离线批量分词（推荐用于预处理阶段）
import tiktoken, json
from pathlib import Path

enc = tiktoken.get_encoding("cl100k_base")   # GPT-4 的基础 BPE 词表

def tokenize_document(doc: dict, max_length: int = 4096) -> list[dict]:
    """
    对单条文档进行分词，并附加元数据。
    超长文档按 max_length 切块，并保留文档 ID 与 token 偏移。
    """
    token_ids = enc.encode(doc["text"], disallowed_special=())
    chunks = []
    for start in range(0, len(token_ids), max_length):
        chunk = token_ids[start:start + max_length]
        if len(chunk) < 64:        # 同时过滤短文档和不足阈值的尾块
            continue
        chunks.append({
            "token_ids": chunk,
            "num_tokens": len(chunk),
            "doc_id": doc["doc_id"],
            "token_offset": start,
            "source": doc.get("source", "unknown"),
            "quality_tier": doc.get("quality_tier", "medium"),
            "tokenizer_name": enc.name,
        })
    return chunks
```

*代码清单6-2：离线批量分词示意代码*

该示例只演示已有编码器的离线编码和切块，不代表目标模型可以直接采用 `cl100k_base`。生产环境必须固定并版本化模型自己的 tokenizer、特殊 Token 契约、词表哈希与切块策略，并做 Token 守恒和偏移检查。

### 6.2.2 词表设计与领域适配：不只是"够用就好"

词表（Vocabulary）是分词器的核心产出，也是训练开始后变更代价较高的组件之一。一旦词表确定，后续数据处理、模型嵌入矩阵、输出 logit 层和特殊 Token 接口都会与之绑定。更换词表通常意味着重新分词数据，并迁移或扩展嵌入与输出参数；若处理不当，还会破坏检查点兼容性。因此，词表设计应在大规模训练前完成验证和版本冻结。

**词表大小的权衡**是首要决策。较大的词表（如 100K 量级）能够将更多高频词和领域专业术语保留为单个 Token，减少序列长度，降低 Transformer 的计算量（因为 attention 复杂度是序列长度的平方）；但更大的嵌入矩阵会增加参数量，且稀有 Token 在训练中见到的样本更少，嵌入质量较低。LLaMA-3 (Grattafiori et al. 2024) 将词表从 LLaMA-2 的 32K 大幅扩展至 128K，并在技术报告中把更大的词表列为改进多语言与代码能力的重要设计之一。嵌入层新增参数可按“新增 Token 数 × hidden size”估算，显存开销还取决于参数精度、是否 tied embedding 以及优化器状态，不能脱离模型配置给出固定 GB 数。

**领域词表扩充（Domain Vocabulary Extension）** 是垂直领域大模型的常见需求。当基础词表对特定领域的专业术语覆盖不足时（如医学术语的分子式、法律术语的专有名称、代码语言的关键字组合），这些词会被切分为多个子 Token，导致：一是序列长度增长，模型上下文窗口中能容纳的领域信息减少；二是模型需要从碎片化的 Token 中重建语义，学习成本更高。

领域词表扩充的常见方案是：收集目标领域的大量专业文本，统计在基础词表下分词后"切割比例最高"（即最常以多 Token 表示）的词汇，选取 Top-K 词汇加入词表，并对应扩展嵌入矩阵（新增 Token 的嵌入向量通常以其子 Token 嵌入的均值初始化，以减少训练初期的分布偏移）。一些中文 LLaMA 衍生项目采用过在原始词表基础上新增中文汉字和词汇的策略；是否能提升中文生成质量和推理效率，需要通过目标任务的消融实验确认。

**跨语言词表平衡** 对多语言基座模型是另一个关键挑战。若词表直接在多语言语料上联合训练，高资源语言可能占据更多词表空间，使低资源语言序列变长。

解决方案是在调用 SentencePiece 之前按目标权重生成多语言训练语料。可按语言数据量使用经验证的幂次平滑或配额采样，并通过字符覆盖率、序列长度和下游评测校准。SentencePiece 的 `input_sentence_size` 只限制或抽样输入句数，不接受“每行采样权重文件”。

代码清单6-3展示了 SentencePiece 多语言词表训练的示意配置。


```python
# SentencePiece 多语言词表训练（示意）
import sentencepiece as spm

spm.SentencePieceTrainer.train(
    input="multilingual_corpus_balanced.txt",
    model_prefix="tokenizer_multilingual_100k",
    vocab_size=100_000,
    model_type="bpe",
    character_coverage=0.9999,   # 确保每种语言基本字符集全覆盖
    byte_fallback=True,           # Unicode 字符不在词表时退化为字节表示
    pad_id=0, unk_id=1, bos_id=2, eos_id=3,
    # 输入文件已由上游采样器按语言权重生成；此参数只限制抽样句数
    input_sentence_size=20_000_000,
    shuffle_input_sentence=True,
)
```

*代码清单6-3：SentencePiece 多语言词表训练配置片段*

参数仅为配置示例，生产环境应通过语种覆盖、OOV/UNK 率和下游评测共同调参。

### 6.2.3 数据格式与序列化：性能决定性选择

数据格式会直接影响 DataLoader 的解析开销、读取模式和吞吐上限；影响幅度取决于存储介质、压缩方式、样本大小和访问模式。以下给出主流格式的工程权衡：

表6-1汇总了相应的对比和工程要点。

*表6-1：数据格式、压缩与访问模式。来源：本书整理。*

| 格式 | 类型 | 顺序读速度 | 随机访问 | 压缩支持 | 跨框架支持 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **JSONL (.jsonl)** | 文本行 | 慢（需 JSON 解析） | 不支持 | 否（需 .gz 组合）| 极好 | 数据交换、调试 |
| **Parquet** | 列式二进制 | 快（列裁剪） | 支持（行组级） | 支持：Snappy/Zstd | 很好（Spark/pandas）| 批处理分析、第5章输出 |
| **Apache Arrow / Feather** | 列式内存 / Arrow IPC 文件 | 极快（可零拷贝） | 支持（依赖索引与批次布局） | 支持：LZ4/Zstd | 好（PyArrow）| 进程间交换、列式批处理与本地缓存 |
| **MDS（Mosaic）** | Shard二进制 | 极快 | Shard级 | 支持：Zstd | 好（Streaming Datasets）| 流式多节点训练的候选方案 |
| **WebDataset (.tar)** | Tar打包 | 快（流式）| Shard级 | 支持：内部文件压缩 | 好（Torchvision）| 多模态训练 |
| **Raw .bin（Token IDs）** | 二进制整型 | 极快（内存映射）| 支持（byte offset）| 否 | 需自实现 | 超大规模预训练 |

对于需要对象存储流式读取和多节点弹性扩缩的 LLM 预训练场景，**MDS 格式** (Mosaic AI Research 2022) 是候选方案之一。它面向流式多节点读取，支持多节点并发访问、shuffle 缓冲区和对象存储按需下载，但会引入特定工具链依赖。若训练集已经完成离线分词且主要依赖本地 NVMe，**Raw .bin 内存映射格式**（Megatron-LM 使用方案）同样常见：它将 Token ID 数组直接写为二进制文件，读取时使用 `np.memmap` 进行内存映射，在本地高性能存储上可减少解析开销。两种方案均应以目标集群上的吞吐、恢复能力和可维护性压测结果为依据。

### 6.2.4 Shard 策略与全局 Shuffle

数据集应当被切分为大量等大小的 shard 文件，而不是存储为单个大文件。Shard 大小需要结合对象存储请求开销、文件系统元数据压力、单节点缓存容量和跨节点负载均衡压测决定：shard 过小会导致文件元数据（文件打开、seek）的开销占比过大；shard 过大会导致跨节点分配时的负载不均衡，且单 shard 损坏会导致更大量的数据不可用。

Shuffle 是预训练数据准备中的另一个关键步骤。未经 shuffle 的数据按来源顺序排列，同一来源的数据集中出现，可能使训练过程连续接触局部分布相近的样本，增加损失波动和顺序偏差。分布式环境中的全局 Shuffle（Global Shuffle）通常通过分片级随机排列、节点间划分和节点内缓冲区近似实现；MDS 提供跨 shard 的流式 shuffle 缓冲区，但其随机性、缓存开销和断点恢复行为仍需按训练框架验证。

---

## 6.3 Packing、Mixing 与 Curriculum 策略

### 6.3.1 序列 Packing：消除 Padding 的"算力税"

在标准的 DataLoader 实现中，一个 batch 内的所有样本被填充（Padding）到同一长度。当训练集中存在大量短文档时（如大量 QA 对、简短代码片段），Padding Token 的比例可能显著升高，这意味着一部分 GPU 计算资源被浪费在对 `<pad>` Token 做无效的注意力计算上。

**序列 Packing（Sequence Packing）** 是解决这一问题的标准工程手段：将多个短文档拼接在同一个序列中，用特殊的 `[EOS]` Token 作为文档边界，提高每个序列中的有效 Token 比例。Attention Mask 中对应地在 `[EOS]` 处切断跨文档的注意力（避免文档 A 的末尾影响文档 B 的开头的 attention），保持各文档的语义独立性。

代码清单6-4展示了贪心序列 Packing 的示意实现。


```python
def greedy_pack_sequences(
    token_id_lists: list[list[int]],
    max_seq_len: int = 4096,
    eos_token_id: int = 2
) -> list[dict]:
    """
    贪心 Bin-Packing：将多个文档 token 列表打包到固定长度序列中。
    返回每个 packed 序列及其 attention mask。
    """
    packed, current_seq, current_mask = [], [], []
    doc_count = 0

    for token_ids in token_id_lists:
        token_ids = token_ids + [eos_token_id]   # 文档结束标记
        if len(current_seq) + len(token_ids) > max_seq_len:
            if current_seq:
                # 用 0 (pad) 填充到 max_seq_len
                pad_len = max_seq_len - len(current_seq)
                packed.append({
                    "input_ids":      current_seq + [0] * pad_len,
                    "attention_mask": current_mask + [0] * pad_len,
                    "num_docs":       doc_count
                })
            current_seq, current_mask, doc_count = [], [], 0

        current_seq.extend(token_ids)
        current_mask.extend([1] * len(token_ids))
        doc_count += 1

    return packed
```

*代码清单6-4：贪心序列 Packing 示例*

对于包含大量短文档的训练集，启用 Packing 通常可以提高有效 Token 吞吐量（Tokens/s）。实际收益取决于文档长度分布、max sequence length、attention mask 实现和硬件配置，应在目标数据集上用 padding ratio 与 Tokens/s 共同验证。

### 6.3.2 多源混采：温度权重与领域比例控制

当训练数据来自多个异构来源（网页语料、代码、学术论文、书籍、企业数据）时，如何在训练过程中控制每种来源的采样比例，是一个直接影响模型能力分布的关键决策。

最常用的方案是**温度采样（Temperature Sampling）**：将每个来源的数据量 $n_i$ 经过温度参数 $T$ 的幂次变换后，归一化为采样权重：

$$p_i = \frac{n_i^{1/T}}{\sum_j n_j^{1/T}}$$

当 $T = 1$ 时，权重与数据量等比；当 $T \to \infty$ 时，各来源趋于均匀。mT5 使用幂次平滑 $p_i \propto n_i^\alpha$ 且 $\alpha=0.3$；按本章 $T=1/\alpha$ 的写法对应 $T\approx3.33$，不是 $T=2$。生产配方应直接记录 $\alpha$ 或明确换算关系。表6-2对比了常见策略。

*表6-2：采样与混采策略收益。来源：本书整理。*

| 混采策略 | 原理 | 优点 | 缺点 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| **等比例采样** (T=1) | 按原始数据量等比 | 最接近真实数据分布 | 小来源被大来源淹没，代码/论文等稀少 | 通用语料预训练初期 |
| **均匀采样** (T→∞) | 每个来源等概率 | 充分覆盖所有来源 | 模型偏向少数来源风格，通用能力下降 | 特定覆盖率实验 |
| **温度/幂次采样** | 对数据量做幂次平滑 | 平衡大小来源，增强覆盖 | 需要调参 | 多语言、多领域混合 |
| **固定比例混采** | 手动设定每源配比 | 完全可控，直接对应业务目标 | 需要人工设计，配比调错代价大 | 有明确业务目标的定制训练（推荐）|
| **课程学习（Curriculum）** | 先用简单/通用数据，后引入复杂数据 | 收敛更稳，特定能力提升更高效 | 需设计难度度量，实现复杂 | 长期大规模训练 |

### 6.3.3 课程学习（Curriculum Learning）

课程学习（Curriculum Learning）是一种在训练过程中**按预设难度或能力目标调整样本分布**的策略。典型方案在训练早期提高较短、噪声较低或领域较通用样本的权重，随后逐步引入更长或更复杂的样本；具体顺序是否有效，需要通过受控实验验证 (Bengio et al. 2009)。

工程实现中的难度或优先级可以来自 Token 序列长度、参考模型困惑度、质量层级或任务能力标签，但这些代理量不一定表示真实学习难度。LLaMA 3 (Grattafiori et al. 2024) 的技术报告提到在预训练后期调整高质量数据的采样权重，这与阶段性数据调度相关，但不能仅据此等同于严格定义下的课程学习。是否采用课程策略，应通过对照实验区分数据质量、采样权重和训练阶段的影响。

---

## 6.4 高效加载、缓存与吞吐诊断

### 6.4.1 DataLoader 的关键配置

PyTorch 的 `DataLoader` 提供了多个直接影响 I/O 吞吐的参数，以下是对大规模预训练场景最有工程影响的几个：

**`num_workers`**：控制并行读取数据的子进程数量。这是最常见的调优点。可以从每 GPU 2-4 个 worker 或每节点 8-16 个 worker 的量级开始压测，但实际最优值必须由 CPU 核数、存储介质、shard 大小、batch size 和预处理开销共同决定。过多 worker 反而会因为进程管理开销和 IPC 争用而降低吞吐。

**`pin_memory=True`**：启用后，DataLoader 会在 CPU 端分配固定内存（Pinned Memory）用于存放 batch，使后续的 CPU→GPU 传输可以使用 DMA（直接内存访问），有机会提升 PCIe 传输效率。收益取决于 batch 大小、tensor 布局、CPU 内存压力和 GPU 拷贝调度，应通过 PyTorch Profiler 验证。

**`prefetch_factor`**：每个 worker 提前预加载的 batch 数量（默认为 2）。适当增大（如 4-8）可以隐藏磁盘读取延迟，但会增加 CPU 内存占用。

代码清单6-5展示了基于 MosaicML Streaming Dataset 的 DataLoader 配置示例。


```python
from torch.utils.data import DataLoader
from streaming import StreamingDataset  # MosaicML Streaming Datasets

dataset = StreamingDataset(
    local="./data/shards/",
    remote="s3://my-bucket/shards/",   # 支持从 S3 流式读取，边下边训
    shuffle=True,
    shuffle_seed=42,
)

dataloader = DataLoader(
    dataset,
    batch_size=16,
    num_workers=12,        # 根据 CPU 核数和 GPU 数量调整
    pin_memory=True,       # 启用固定内存，加速 CPU→GPU 传输
    prefetch_factor=4,     # 每 worker 预取 4 个 batch
    persistent_workers=True,  # 避免 epoch 间 worker 重启的开销
)
```

*代码清单6-5：MosaicML Streaming Dataset 配置*

代码清单6-6展示了基于 `np.memmap` 的二进制 Token ID 数据集示意实现。


```python
# 应对千万级小文件 IO 优化的 Memmap 二进制加载器伪代码
import numpy as np
class MemmapDataset(torch.utils.data.Dataset):
    def __init__(self, bin_path, seq_len=4096):
        # 使用 np.memmap 映射大型二进制 .bin 文件 (Raw Token IDs)
        # 无需预先将整个数据集载入内存，由 OS Page Cache 支持按需分页读取
        self.seq_len = seq_len
        self.data = np.memmap(bin_path, dtype=np.uint16, mode='r')
        self.total_tokens = len(self.data)
        self.num_samples = self.total_tokens // self.seq_len

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        start_idx = idx * self.seq_len
        # 切片操作较轻量，由底层 C 代码和 OS 内存分页完成，吞吐较高
        chunk = self.data[start_idx : start_idx + self.seq_len]
        return torch.from_numpy(chunk.astype(np.int64))
```

*代码清单6-6：基于 np.memmap 的 Token ID 数据集*

### 6.4.2 吞吐瓶颈诊断：三步系统化排查

当 GPU 利用率不达预期时，按以下系统化步骤排查。图6-1汇总了对应的吞吐瓶颈诊断流程。

![图6-1：吞吐瓶颈诊断流程图](../../images/part2/Wang-Chap06-Fig01.svg)

*图6-1：吞吐瓶颈诊断流程图。来源：本书自绘；Alt text：按 GPU 等待、磁盘 I/O 与 CPU、PCIe 传输三个层级排查输入管道瓶颈的流程图。*

**Step 1 - 确认 GPU 是否在等数据**：运行 `nvidia-smi dmon -s u` 监控 SM 利用率；若 SM 利用率周期性下降且 `sm_active` 间歇性接近 0，说明 GPU 可能正在等待。同时检查 MFU（Model FLOPS Utilization）和 DataLoader wait time，判断问题是否来自数据管线。

**Step 2 - 定位 I/O 层级**：运行 `iostat -x 1` 监控磁盘 I/O；如果磁盘利用率、等待时间或队列长度长期高于项目基线，说明磁盘可能是瓶颈。同时用 `top` 或 `htop` 检查 DataLoader worker 进程的 CPU 占用，若 CPU 核心长期打满，说明在线分词/解压可能是瓶颈。

**Step 3 - 检查 PCIe 传输**：使用 PyTorch 的 Profiler 记录 `cudaMemcpyH2D` 的时间占比；若 H2D 传输在 step 时间中占比异常偏高，说明 PCIe 传输可能是瓶颈，需要启用 `pin_memory` 或优化 tensor 内存布局。

### 6.4.3 训练前 Smoke Test：上线前 30 分钟的自动检验

在正式启动长周期预训练任务之前，应执行短周期的 **Smoke Test（冒烟测试）**：使用真实 shard 文件和 DataLoader 配置运行有限训练步数，具体步数根据启动开销、缓存预热和故障模式确定，重点检验以下指标：

- **DataLoader 吞吐**：Token/s 是否达到目标值（可根据 GPU 数量和 MFU 目标预计算）
- **GPU 利用率**：是否达到项目基线，且不存在周期性等待数据的波动
- **Loss 初始值**：是否在合理范围内（对于 LLM，随机初始化的 Loss 约等于 ln(vocab_size)，如 vocab 为 100K 则 Loss 初始值约 11.5）
- **无异常崩溃**：DataLoader 没有 worker crash，CUDA 没有 OOM

这类 Smoke Test 可以在正式训练前暴露大量配置问题，避免开篇案例中"训练跑起来后才发现管线是瓶颈"的高代价错误。

### 6.4.4 多节点分布式读取：避免"数据孤岛"

当训练规模扩展到多机多卡（如 8 台服务器 × 8 GPU = 64 GPU）时，数据加载面临单机场景不会遇到的新挑战：**如何让所有节点高效、无冲突地读取同一个数据集，同时保证全局数据分布的正确性（不重复、不遗漏、shuffle 随机性全局一致）？**

一种常见但需要容量验证的方案是共享 NFS 挂载：所有节点从同一文件系统读取 shard。该方案配置简单，在节点较少或存储后端具备足够吞吐时可以工作；随着并发读取增加，共享元数据服务和网络带宽可能成为瓶颈，随机访问延迟也通常高于本地 SSD。是否采用该方案应通过目标并发下的吞吐、尾延迟和故障恢复测试决定。

**方案一：本地 SSD + 数据预拷贝（Data Pre-staging）**。在训练开始前，将 shard 文件预先分发（rsync 或 S3 批量下载）到每个节点的本地 NVMe SSD 上，训练期间各节点只读本地磁盘。这种方案通常具有较低的读取延迟，但需要额外的存储空间和预拷贝时间，耗时取决于数据量、网络带宽和拷贝并发。Shard 可以采用“全局排列后静态划分”的策略：先按固定种子排列全部 shard，再按节点编号均匀分配（节点 0 取 shard 0, 8, 16...，节点 1 取 shard 1, 9, 17...）。实现时还需处理节点数量变化、训练续跑和尾部分片不均衡问题。

**方案二：MosaicML Streaming 从对象存储流式读取**。数据集存放在 S3/GCS 等对象存储上，各节点在训练期间通过 `StreamingDataset` 按需下载 shard，本地磁盘作为可配置缓存层。这种方案无需在训练前完整预拷贝数据，并便于节点接入；其局限是依赖稳定的对象存储吞吐和网络时延，也需要验证缓存淘汰、重复读取、断点恢复和云端请求成本，不适合 shard 过小或对尾延迟敏感的场景。

代码清单6-7展示了多节点分布式训练中的 DataLoader 配置示意。


```python
# 多节点分布式训练中的 DataLoader 配置
import torch.distributed as dist
from torch.utils.data import DistributedSampler
from streaming import StreamingDataset

# 初始化分布式
rank = dist.get_rank()
world_size = dist.get_world_size()

# MosaicML Streaming：S3 流式读取，节点间自动协调 shard 分配
dataset = StreamingDataset(
    local=f"/nvme/cache/rank_{rank}/",     # 每节点独立的本地缓存目录
    remote="s3://my-bucket/pretrain_shards/",
    shuffle=True,
    shuffle_seed=42,
    num_canonical_nodes=world_size,         # 按总节点数进行 shard 分发
)

# 每个 rank 自动接收不重叠的 shard 子集
dataloader = DataLoader(
    dataset,
    batch_size=8,          # 每 GPU 的 micro-batch size
    num_workers=8,
    pin_memory=True,
    persistent_workers=True,
)
```

*代码清单6-7：多节点分布式 DataLoader 配置*

**避免重复读取**是多节点分布式 DataLoader 的一个常见易错点：如果各节点的 DataLoader 没有进行适当的 rank-aware 划分，每个节点会独立读取完整数据集，导致所有节点看到相同的数据顺序，梯度更新实际上是在重复数据上进行的——等效于 batch size 没有随着节点数增加而正确扩展。对于非 `StreamingDataset` 的自定义数据集，需要使用 `DistributedSampler`，并在每个 epoch 开始时调用 `sampler.set_epoch(epoch)` 以确保不同 epoch 之间的 shuffle 随机性。

**全局 Token 计数一致性检验**：在分布式训练中，每个 rank 实际处理的 Token 数量应当接近。若各 rank 的 Token 计数出现明显差异，说明数据分发或 DataLoader 配置存在问题，需要在 Smoke Test 阶段通过 `dist.all_reduce` 对各 rank 的 batch 计数进行汇总检验。



---

## 6.5 工程案例与性能优化清单

### 图与案例

图6-2展示了相应的流程或结构。

![图6-2：训练输入管道分层图](../../images/part2/Wang-Chap06-Fig02.svg)

*图6-2：训练输入管道分层图。来源：本书自绘；Alt text：从存储介质、shard 格式、解压与反序列化、分词、批组装到 CPU 至 GPU 传输的输入管道分层示意图。*

### 案例：从 JSONL+在线分词 到 MDS+离线分词 的迁移收益

接续开篇匿名化复合案例，下面给出完成存储格式迁移后的压测对比模板。表中不写固定数值，是为了避免将某个集群的结果误读为通用收益；实际结果取决于硬件、存储、数据格式、batch size 和框架实现。

**迁移前**（JSONL.gz，HDD，在线分词）：

- 记录磁盘读取速度、对象存储请求延迟和 DataLoader wait time。
- 记录端到端 Tokens/s、GPU utilization/MFU 和 CPU 解压/分词占用。
- 记录每个 shard 的读取失败、重试和坏样本比例。

**迁移后**（MDS，NVMe SSD，离线预分词）：

- 记录同一 batch size、同一模型配置下的端到端 Tokens/s。
- 记录 GPU wait time 是否下降，DataLoader 是否仍是瓶颈。
- 记录迁移带来的额外存储成本、预处理耗时和数据校验成本。

**核心收益的核算方式**：比较迁移前后的端到端 Tokens/s、DataLoader wait time、GPU wait time 和预处理总成本，再折算为达到同等训练 Token 所需的 GPU 小时。只有在同一模型配置、同一 batch size 和同一训练目标下，迁移前后的收益才具备可比性。

### 6.5.1 输入管道优化检查清单

以下是一份可直接使用的输入管道优化检查清单，建议在每个新训练任务启动前逐项核对：

**存储与格式**

- [ ] 数据以二进制格式存储（MDS / .bin memmap），而非 JSONL
- [ ] 存储在高速设备（NVMe SSD / 高性能网络存储），而非 HDD 或 NFS
- [ ] Shard 大小已通过目标集群压测确定
- [ ] 数据已完成校验和（checksum）验证，确保无损坏 shard

**分词与序列化**

- [ ] 分词已于预处理阶段离线完成，DataLoader 不做在线分词
- [ ] 序列已打包（Packing），padding Token 比例低于项目基线
- [ ] 已启用全局 Shuffle（跨 shard 的随机性）
- [ ] 序列长度分布与目标 max_seq_len 匹配

**DataLoader 配置**

- [ ] `num_workers` 已通过 Smoke Test 调参，而非直接套用固定倍数
- [ ] `pin_memory=True`
- [ ] `persistent_workers=True`（避免 epoch 间重启开销）
- [ ] 已运行 Smoke Test，并确认 GPU util、MFU 和 DataLoader wait time 达到项目基线

**监控与可观测性**

- [ ] 训练过程中持续记录 Tokens/s、GPU util、DataLoader wait time
- [ ] 设置了 DataLoader 超时告警（如 batch 等待 > 10s 触发告警）
- [ ] 保留了完整的数据来源元数据，支持问题回溯

---

## 本章小结

本章以匿名化复合案例说明 I/O 瓶颈如何导致 GPU 空转和成本增加，并比较 BPE、WordPiece 与 SentencePiece 的工程取舍，以及 JSONL、Parquet、Arrow、MDS、WebDataset 和内存映射文件的访问特征。Packing 用于降低 Padding 造成的无效计算，但必须处理尾部样本、跨文档边界和注意力隔离；温度采样与课程学习则需要结合目标分布和训练阶段校准。

输入管道的验收应同时观察 DataLoader 等待时间、存储与网络吞吐、CPU 利用率、GPU 利用率和模型计算利用率，不能以单一指标归因。多节点读取还需区分 global rank、local rank、node rank 和缓存共享边界。本章6.5.1节的检查清单用于训练启动前核验，第7章进一步讨论数据版本的模型效果评估与运营闭环。

## 参考文献

Asgari E, El Kheir Y, Javaheri M A S (2025) MorphBPE: A Morpho-Aware Tokenizer Bridging Linguistic Complexity for Efficient LLM Training Across Morphologies. arXiv preprint arXiv:2502.00894.

Bengio Y, Louradour J, Collobert R, Weston J (2009) Curriculum Learning. In: Proceedings of the 26th Annual International Conference on Machine Learning, pp 41-48.

Brown T B, Mann B, Ryder N, Subbiah M, Kaplan J, Dhariwal P, Neelakantan A, Shyam P, Sastry G, Askell A, Agarwal S, Herbert-Voss A, Krueger G, Henighan T, Child R, Ramesh A, Ziegler D M, Wu J, Winter C, Hesse C, Chen M, Sigler E, Litwin M, Gray S, Chess B, Clark J, Berner C, McCandlish S, Radford A, Sutskever I, Amodei D (2020) Language Models are Few-Shot Learners. In: Advances in Neural Information Processing Systems 33, pp 1877-1901. arXiv preprint arXiv:2005.14165.

Grattafiori A, Dubey A, Jauhri A, Pandey A, Kadian A, Al-Dahle A, Letman A, Mathur A, Schelten A, Vaughan A, others (2024) The Llama 3 Herd of Models. arXiv preprint arXiv:2407.21783.

Kudo T, Richardson J (2018) SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing. In: Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing: System Demonstrations, pp 66-71.

Mosaic AI Research (2022) MosaicML Streaming. GitHub repository. <https://github.com/mosaicml/streaming>.

Sennrich R, Haddow B, Birch A (2016) Neural Machine Translation of Rare Words with Subword Units (BPE). In: Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics, pp 1715-1725.

Xue L, Constant N, Roberts A, Kale M, Al-Rfou R, Siddhant A, Barua A, Raffel C (2021) mT5: A Massively Multilingual Pre-trained Text-to-Text Transformer. In: Proceedings of the 2021 Conference of the North American Chapter of the Association for Computational Linguistics, pp 483-498.
