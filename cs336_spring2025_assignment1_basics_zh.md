# CS336 作业 1（基础）：从零构建 Transformer 语言模型

版本 1.0.6
CS336 教学团队  
2025 春季

---

## 1 作业概览

在本次作业中，你将从零实现训练标准 Transformer 语言模型（LM）所需的全部组件，并训练若干模型。

### 你将实现
1. 字节对编码（BPE）tokenizer（§2）
2. Transformer 语言模型（§3）
3. 交叉熵损失函数与 AdamW 优化器（§4）
4. 训练循环，支持模型与优化器状态的序列化与加载（§5）

### 你将运行
1. 在 TinyStories 数据集上训练一个 BPE tokenizer。
2. 用已训练的 tokenizer 将数据集转换为整数 ID 序列。
3. 在 TinyStories 数据集上训练一个 Transformer LM。
4. 使用已训练的 Transformer LM 生成样本并评估困惑度（perplexity）。
5. 在 OpenWebText 上训练模型，并将取得的困惑度提交到排行榜。

### 你可以使用的内容
我们期望你从零实现这些组件。特别地，禁止使用 torch.nn、torch.nn.functional 或 torch.optim 中除以下条目以外的定义：
- torch.nn.Parameter
- torch.nn 中的容器类（例如 Module、ModuleList、Sequential 等）1
- torch.optim.Optimizer 基类

可使用其他任何 PyTorch 定义。如不确定某函数/类是否允许，请在 Slack 提问；当有疑问时，请思考使用它是否违背了“from-scratch”精神。

> 1 参见 https://pytorch.org/docs/stable/nn.html#containers 获取完整列表。

### 关于 AI 工具的声明
允许就底层编程或高层概念问题向 LLM（如 ChatGPT）提问。

强烈建议在完成作业时关闭 IDE 的 AI 自动补全（如 Cursor Tab、GitHub Copilot）；非 AI 自动补全（如函数名补全）完全可以。

### 代码结构
所有作业代码与本文写作都在 GitHub 仓库：
https://github.com/stanford-cs336/assignment1-basics  
请 git clone 仓库。如有更新，我们会通知你 git pull 获取最新版本。

1. `cs336_basics/*`：你编写代码的地方。里面最初是空的，你可以完全从零开始。
2. `adapters.py`：需具备的功能列表。对每个功能（如 scaled dot product attention），在对应实现（如 `run_scaled_dot_product_attention`）里调用你自己的代码。注意：改动 `adapters.py` 不应包含实质逻辑；它只是胶水代码。
3. `test_*.py`：包含所有必须通过的测试（如 `test_scaled_dot_product_attention`），这些测试会调用 `adapters.py` 定义的钩子。不要修改测试文件。

### 如何提交
需向 Gradescope 提交以下文件：
- `writeup.pdf`：回答所有书面问题，需排版。
- `code.zip`：包含你编写的全部代码。

排行榜提交：向 https://github.com/stanford-cs336/assignment1-basics-leaderboard 提交 PR。详见该仓库 README.md。

### 数据集获取
本作业使用两份预处理数据集：TinyStories [Eldan & Li, 2023] 与 OpenWebText [Gokaslan et al., 2019]。两者均为单个大型纯文本文件。若在课上，可在任意非 head 节点机器的 `/data` 找到这些文件。若在家，按 README.md 内命令下载。

> **低资源/降规模提示：初始化**
> 作业讲义会给出在少/无 GPU 资源下完成部分内容的建议，例如缩小数据集或模型规模，或解释如何在 MacOS 集成 GPU 或 CPU 上运行训练。你会在蓝色框中看到这些提示。即使有 GPU 资源，这些提示也能帮助加速迭代，推荐阅读。

> **低资源/降规模提示：在 Apple Silicon 或 CPU 上完成作业 1**
> 用官方解法代码，在 36 GB RAM 的 Apple M3 Max 上，使用 Metal GPU（MPS）训练一个能生成流畅文本的 LM <5 分钟，CPU 下约 30 分钟。若这些名词不熟悉也无需担心；只要实现正确且高效，较新的笔记本即可训练一个小模型生成简单儿童故事。
> 后续会说明在 CPU 或 MPS 上需要的改动。

---

## 2 字节对编码（BPE）Tokenizer

本部分将训练并实现一个基于字节级的 BPE tokenizer [Sennrich et al., 2016; Wang et al., 2019]。我们会将任意（Unicode）字符串表示成字节序列，并在该字节序列上训练 tokenizer。之后会用此 tokenizer 将文本（字符串）编码成 tokens（整数序列）以供语言建模。

### 2.1 Unicode 标准
Unicode 是将字符映射到整数码点的文本编码标准。截至 Unicode 16.0（2024 年 9 月发布），共定义 168 种文字、154,998 个字符。例如字符 “s” 的码点是 115（记作 U+0073，前缀 U+，0073 是 115 的十六进制），字符 “牛” 的码点是 29275。在 Python 中，用 `ord()` 将单个 Unicode 字符转为整数码点，用 `chr()` 将整数码点转回字符。

```python
>>> ord('牛')
29275
>>> chr(29275)
'牛'
```

**题目 (unicode1)：理解 Unicode（1 分）**
(a) `chr(0)` 返回什么 Unicode 字符？
交付：一句话回答。

(b) 该字符的字符串表现（`__repr__()`）与打印表现有何不同？  
交付：一句话回答。

(c) 该字符出现在文本中会怎样？可以在 Python 里试试以下是否符合预期：
```python
>>> chr(0)
>>> print(chr(0))
>>> "this is a test" + chr(0) + "string"
>>> print("this is a test" + chr(0) + "string")
```
交付：一句话回答。

### 2.2 Unicode 编码
Unicode 标准定义字符到码点的映射，但直接在码点上训练 tokenizer 不现实：词表约 15 万且稀疏。我们改用 Unicode 编码，将字符转为字节序列。标准定义了 UTF-8、UTF-16、UTF-32，其中 UTF-8 是主流（>98% 网页）。

在 Python 中，可用 `encode()` 将字符串编码为 UTF-8 bytes；对 bytes 对象迭代或 `list()` 可查看底层字节值；用 `decode()` 解码 UTF-8 bytes 为字符串。

```python
>>> test_string = "hello! こんにちは!"
>>> utf8_encoded = test_string.encode("utf-8")
>>> print(utf8_encoded)
b'hello! \xe3\x81\x93\xe3\x82\x93\xe3\x81\xab\xe3\x81\xa1\xe3\x81\xaf!'
>>> print(type(utf8_encoded))
<class 'bytes'>
>>> list(utf8_encoded)
[104, 101, 108, 108, 111, 33, 32, 227, 129, 147, 227, 130, 147, 227, 129, 171, 227, 129,
161, 227, 129, 175, 33]
>>> print(len(test_string))
13
>>> print(len(utf8_encoded))
23
>>> print(utf8_encoded.decode("utf-8"))
hello! こんにちは!
```

将 Unicode 码点序列转成字节序列（0–255），词表仅 256，更易处理。使用字节级 tokenization 不会有 out-of-vocabulary 问题，因为任意输入文本都能表示为 0–255 的整数序列。

**题目 (unicode2)：Unicode 编码（3 分）**
(a) 为什么在训练 tokenizer 时 prefer 用 UTF-8 字节而不是 UTF-16/UTF-32？可比较不同编码输出。  
交付：1–2 句话。

(b) 考虑下面（错误的）函数，意图将 UTF-8 byte string 解码为 Unicode 字符串。为什么它不正确？给出一个输入 bytestring 的例子会导致错误结果。
```python
def decode_utf8_bytes_to_str_wrong(bytestring: bytes):
    return "".join([bytes([b]).decode("utf-8") for b in bytestring])
>>> decode_utf8_bytes_to_str_wrong("hello".encode("utf-8"))
'hello'
```
交付：示例输入 bytestring + 一句话解释函数为何错误。

(c) 给出一个无法解码为任何 Unicode 字符的两字节序列。  
交付：示例 + 一句话解释。

### 2.3 子词（Subword）tokenization
字节级 tokenization 避免 OOV，但序列很长，训练慢且会产生长依赖。子词 tokenization 介于词级与字节级之间：字节词表 256，通过增大词表来压缩输入序列。例如若字节序列 `b'the'` 常见，可为其分配一项，将 3 token 减为 1。

如何选择子词？Sennrich 等 [2016] 用 BPE（Gage, 1994）：迭代地将最频繁的相邻字节对替换为新 token。这样扩充词表以最大化压缩；常见的词最终会成为单个子词单位。用 BPE 构造词表的子词 tokenizer 常称 BPE tokenizer。本作业实现“字节级 BPE tokenizer”，词表元素是字节或合并的字节序列，兼顾 OOV 处理与序列长度。构造 BPE 词表的过程即训练 tokenizer。

### 2.4 BPE Tokenizer 训练
BPE 训练包含三个主要步骤。

**词表初始化**：词表是 bytestring token 到整数 ID 的一一映射。字节级 BPE 初始词表即所有字节，共 256 个。

**预分词（pre-tokenization）**：直接在全文统计相邻字节频次并逐次合并代价高，并且可能导致只因标点不同的 token 拥有不同 ID（如 dog! vs dog.）。为避免此问题，先进行粗粒度预分词，便于统计相邻字符出现频次。每个预 token 用 UTF-8 字节序列表示。

Sennrich 等 [2016] 的原始实现仅按空格切分（`s.split(" ")`）。我们则使用 GPT-2 的 regex 预分词（Radford et al., 2019），来自 https://github.com/openai/tiktoken/pull/234/files：
```python
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
```
可交互尝试以理解其行为：
```python
>>> import regex as re  # 需要 regex 包
>>> re.findall(PAT, "some text that i'll pre-tokenize")
['some', ' text', ' that', ' i', "'ll", ' pre', '-', 'tokenize']
```
在代码中应使用 `re.finditer` 避免存储全部预 token。

**计算 BPE 合并**：将输入文本预分词并转为 UTF-8 字节序列后，迭代统计每个字节对频次并找出最高频对 (A,B)，将其出现处合并成新 token “AB”，并加入词表。最终词表大小 = 初始 256 + 合并次数。为效率，训练时不跨预 token 边界考虑字节对2。频次并列时按字典序较大的对获胜。例如最高频对若有 (“A”,“B”),(“A”,“C”),(“B”,“ZZ”),(“BA”,“A”)，则选择 (“BA”,“A”)：
```python
>>> max([("A", "B"), ("A", "C"), ("B", "ZZ"), ("BA", "A")])
('BA', 'A')
```

**特殊 token**：某些字符串（如 `<|endoftext|>`) 用于编码元信息（如文档边界）。编码时希望这些特殊 token 始终保持为单一 token。需将这些特殊 token 加入词表并赋固定 ID。

Sennrich 等 [2016] 的算法 1 给出了低效实现，可先作为练习以加深理解。

> 2 原始 BPE [Sennrich et al., 2016] 添加了词尾 token；在字节级 BPE 中不再添加，因为词表已包含空格和标点，学习到的合并会自然反映词边界。

**示例 (bpe_example)：BPE 训练示例**
来自 Sennrich 等 [2016] 的简化示例。语料：
```
low low low low low
lower lower widest widest widest
newest newest newest newest newest newest
```
词表有特殊 token `<|endoftext|>`。

- 词表初始化：包含 `<|endoftext|>` 和 256 个字节。
- 预分词：此处为简单空格切分，计数得到 `{low:5, lower:2, widest:3, newest:6}`。可用 `dict[tuple[bytes], int]` 表示，如 `{(l,o,w):5, ...}`。注意单个字节在 Python 也是 bytes 对象；Python 没有单字节或单字符类型。
- 合并：统计相邻字节对并按词频加总，得到 `{lo:7, ow:7, we:8, er:2, wi:3, id:3, de:3, es:9, st:9, ne:6, ew:6}`。频次并列的 ('es') 与 ('st') 取字典序大的 ('st')。合并后预 token 变为 `{(l,o,w):5, (l,o,w,e,r):2, (w,i,d,e,st):3, (n,e,w,e,st):6}`。第二轮最高频为 (e,st)=9，合并为 `{(l,o,w):5, (l,o,w,e,r):2, (w,i,d,est):3, (n,e,w,est):6}`。继续下去，最终合并序列为 `['s t', 'e st', 'o w', 'l ow', 'w est', 'n e', 'ne west', 'w i', 'wi d', 'wid est', 'low e', 'lowe r']`。若取前 6 次合并，序列为 `['s t', 'e st', 'o w', 'l ow', 'w est', 'n e']`，词表将包含 `<|endoftext|>`、256 字节、以及 `st, est, ow, low, west, ne`。用此词表，单词 `newest` 会被 tokenize 成 `[ne, west]`。

### 2.5 体验 BPE 训练

我们在 TinyStories 上训练字节级 BPE tokenizer。先浏览数据集以熟悉内容。

**预分词并行化**：主要瓶颈是预分词，可用 `multiprocessing` 并行。推荐按特殊 token 边界分块，并用提供的起止位置（starter 代码：https://github.com/stanford-cs336/assignment1-basics/blob/main/cs336_basics/pretokenization_example.py）分发任务。由于我们从不跨文档边界合并，此分块总是合法，无需处理“巨大语料中没有 `<|endoftext|>`”的边缘情况。

**预分词前移除特殊 token**：在用 regex 预分词（`re.finditer`）前，应从语料（或块）中移除所有特殊 token，并按特殊 token 分割，避免跨界合并。例如 `[Doc 1]<|endoftext|>[Doc 2]`，应在 `<|endoftext|>` 处分割，分别预分词 `[Doc 1]` 与 `[Doc 2]`，确保不跨文档合并。可用 `re.split`，分隔符为 `"|".join(special_tokens)`（注意 `re.escape` 处理特殊字符）。测试 `test_train_bpe_special_tokens` 会检查这一点。

**合并步骤优化**：朴素实现每次合并都遍历所有字节对，极慢。实际上，只有与被合并对重叠的计数会变化，因此可为所有对建立索引并增量更新频次，而非每轮全量统计，可显著提速。合并部分在 Python 中不可并行，但可通过缓存获得加速。

> **低资源/降规模提示：Profiling**
> 使用 cProfile 或 scalene 找到瓶颈，重点优化。

> **低资源/降规模提示：“Downscaling”**
> 先在小子集上训练 tokenizer（如 TinyStories 验证集，22K 文档 vs 全量 2.12M），以便快调试。选择足够大的 debug 集以保留瓶颈，但又不至于太慢。

**题目 (train_bpe)：BPE Tokenizer 训练（15 分）**  
交付：编写函数，给定输入文本文件路径，训练字节级 BPE tokenizer。函数应至少处理以下参数：
- `input_path: str` 训练数据文本文件路径
- `vocab_size: int` 最大最终词表大小（含初始字节、合并产生的 token、特殊 token）
- `special_tokens: list[str]` 要加入词表的特殊 token，除此之外不影响训练

函数返回：
- `vocab: dict[int, bytes]` 词表，映射 token ID → token 字节
- `merges: list[tuple[bytes, bytes]]` 合并序列，按创建顺序排列

测试：先实现测试适配器 `[adapters.run_train_bpe]`，再运行 `uv run pytest tests/test_train_bpe.py`。实现需通过所有测试。可选（工作量大）：用 C++/Rust 加速关键部分，注意内存拷贝与构建说明；GPT-2 regex 在多数引擎性能不佳，Python 的 `regex` 包或 Oniguruma 较快。

**题目 (train_bpe_tinystories)：在 TinyStories 上训练 BPE（2 分）**
(a) 在 TinyStories 上训练字节级 BPE tokenizer，最大词表 10,000，加入 `<|endoftext|>`。将词表与 merges 序列化到磁盘。训练耗时与内存？词表中最长的 token 是什么？合理吗？  
资源要求：≤30 分钟（无 GPU），≤30GB RAM  
提示：使用多进程预分词可 <2 分钟。事实：(a) `<|endoftext|>` 是数据中文档分隔符；(b) `<|endoftext|>` 在应用 BPE 合并前单独处理。
交付：1–2 句话。

(b) 对代码做 profiling。训练中最耗时部分是什么？  
交付：1–2 句话。

**题目 (train_bpe_expts_owt)：在 OpenWebText 上训练 BPE（2 分）**
(a) 在 OpenWebText 上训练字节级 BPE tokenizer，最大词表 32,000。序列化词表与 merges。最长 token 是什么？合理吗？  
资源要求：≤12 小时（无 GPU），≤100GB RAM  
交付：1–2 句话。

(b) 比较在 TinyStories 与 OpenWebText 上训练得到的 tokenizer。  
交付：1–2 句话。

### 2.6 BPE Tokenizer：编码与解码
上一部分训练得到词表与 merges。现在实现 tokenizer，加载给定词表与 merges，把文本编码/解码为 token IDs。

#### 2.6.1 编码
编码步骤与训练镜像：
1. **预分词**：对输入序列预分词，每个预 token 变成 UTF-8 字节序列。合并仅在预 token 内进行，不跨越边界。
2. **应用合并**：按训练时的合并顺序依次应用。

**示例 (bpe_encoding)**  
输入 `'the cat ate'`，词表  
`{0: b' ', 1: b'a', 2: b'c', 3: b'e', 4: b'h', 5: b't', 6: b'th', 7: b' c', 8: b' a', 9: b'the', 10: b' at'}`，merges 为 `[(b't', b'h'), (b' ', b'c'), (b' ', b'a'), (b'th', b'e'), (b' a', b't')]`。  
预分词得到 `['the', ' cat', ' ate']`。  
对 `'the'`，初始 `[b't', b'h', b'e']`，先应用 `(b't', b'h')` 得 `[b'th', b'e']`，再应用 `(b'th', b'e')` 得 `[b'the']`，编码为 `[9]`。  
对 `' cat'`，最终 `[b' c', b'a', b't']` → `[7, 1, 5]`。  
对 `' ate'`，最终 `[b' at', b'e']` → `[10, 3]`。  
最终编码 `[9, 7, 1, 5, 10, 3]`。

**特殊 token**：构造 tokenizer 时应正确处理用户定义的特殊 token（若未在词表则追加）。

**内存考虑**：若需对无法放入内存的大文件进行 tokenize，应分块处理，保证 token 不跨块边界，以保持与整段一次性 tokenize 等价。

#### 2.6.2 解码
解码时查表：将每个 ID 映射为 bytes，拼接后解码为 Unicode 字符串。输入 ID 序列不保证合法（用户可能输入任意 ID 序列），若无法解码，应用 Unicode 替换字符 U+FFFD。`bytes.decode` 的 `errors='replace'` 可自动替换非法数据。

**题目 (tokenizer)：实现 tokenizer（15 分）**  
交付：实现 `Tokenizer` 类，给定词表与 merges，完成文本↔ID 的编码解码，并支持用户提供的特殊 token（若不在词表则追加）。推荐接口：
```python
def __init__(self, vocab, merges, special_tokens=None)
def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None)
def encode(self, text: str) -> list[int]
def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]
def decode(self, ids: list[int]) -> str
```
测试：先实现适配器 `[adapters.get_tokenizer]`，再运行 `uv run pytest tests/test_tokenizer.py`。

**题目 (tokenizer_experiments)：Tokenizer 实验（4 分）**
(a) 随机采样 TinyStories 与 OpenWebText 各 10 篇文档，用已训练的两个 tokenizer（10K、32K 词表）编码，计算各自的压缩率（bytes/token）。  
交付：1–2 句话。

(b) 用 TinyStories tokenizer 对 OpenWebText 样本 tokenize，会怎样？比较压缩率或定性描述。  
交付：1–2 句话。

(c) 估计 tokenizer 的吞吐（bytes/s）。Tokenize Pile 数据集（825GB 文本）需要多久？  
交付：1–2 句话。

(d) 用两个 tokenizer 分别对各自的训练与开发集编码为整数 token 序列，建议以 `uint16` NumPy 数组序列化。为什么 `uint16` 合适？  
交付：1–2 句话。

---

## 3 Transformer 语言模型架构

语言模型输入为批量整数 token 序列（`torch.Tensor` 形状 `(batch_size, sequence_length)`），输出批量词表分布（`torch.Tensor` 形状 `(batch_size, sequence_length, vocab_size)`），表示每个位置的下一 token 分布。训练时用下一 token 的交叉熵损失；推理生成时取末位置分布采样或取最大概率，追加到输入重复迭代。

本部分将从零搭建 Transformer 语言模型，先概述，再逐步细化各组件。

### 3.1 Transformer LM
给定 token ID 序列，Transformer 通过输入 embedding 将 ID 转为向量，经过 `num_layers` 个 Transformer block，再用线性投影（输出 embedding/LM head）产生下一 token logits。见图 1。

#### 3.1.1 Token Embeddings
第一步：用 token embedding 层将 `(batch_size, sequence_length)` 的整数张量映射到 `(batch_size, sequence_length, d_model)` 的向量序列，向量包含 token 身份信息（图 1 红色）。

#### 3.1.2 Pre-norm Transformer Block
嵌入后，激活通过若干结构相同的层（block）。每个 block 输入/输出形状均为 `(batch_size, sequence_length, d_model)`，通过自注意力聚合序列信息，再用前馈网络非线性变换。

### 3.2 输出归一化与输出 embedding
经过 `num_layers` blocks 后，将最终激活转成词表分布。我们实现 pre-norm Transformer（§3.5），需要在最后一个 block 后使用层归一化以保证输出尺度合适。然后用线性层将激活映射为下一 token logits（如 Radford et al. 2018 式 2）。

### 3.3 备注：批处理、einsum 与高效计算
Transformer 中多处是“批处理”相同操作：
- batch 维度：对每个样本做同样前向。
- 序列长度：RMSNorm、前馈等“按位置”操作独立作用于每个位置。
- 注意力头：多头注意力在各头上并行。

PyTorch 的许多操作可接受前置“批样式”维度并自动广播；用 einsum（`torch.einsum` 或 `einops`/`einx`）能更易读地表达重排与张量收缩。建议学习 einsum 记法；文档见 einops/einx。

**示例 (einstein_example1)：用 einops.einsum 做批量矩阵乘**
```python
import torch
from einops import rearrange, einsum
# D: (batch, seq, d_in), A: (d_out, d_in)
Y = einsum(D, A, "batch sequence d_in, d_out d_in -> batch sequence d_out")
# 或允许 D 有任意前导批维：
Y = einsum(D, A, "... d_in, d_out d_in -> ... d_out")
```

**示例 (einstein_example2)：用 rearrange 做广播操作**
```python
images = torch.randn(64, 128, 128, 3)
dim_by = torch.linspace(0.0, 1.0, 10)
dimmed_images = einsum(images, dim_by,
    "batch height width channel, dim_value -> batch dim_value height width channel")
```

**示例 (einstein_example3)：用 rearrange 做像素混合**
```python
channels_last = torch.randn(64, 32, 32, 3)
B = torch.randn(32*32, 32*32)
channels_first = rearrange(channels_last, "b h w c -> b c (h w)")
channels_first_transformed = einsum(
    channels_first, B, "b c pin, pout pin -> b c pout")
channels_last_transformed = rearrange(
    channels_first_transformed, "b c (h w) -> b h w c", h=32, w=32)
```
einsum 自带形状文档，更易读，也便于处理额外批维。

### 3.3.1 数学记号与内存布局
许多论文用行向量记号，与 NumPy/PyTorch 的行优先内存匹配；线性变换写作 `y = x W^T`。线性代数更常用列向量，写作 `y = W x`。我们在数学上使用列向量，但 PyTorch 是行主序；若用 einsum 则无需担心。否则要注意矩阵乘的方向。

### 3.4 基本模块：Linear 与 Embedding

#### 3.4.1 参数初始化
良好初始化有助于训练稳定与收敛。预范式（pre-norm）Transformer 较鲁棒，但初始化仍重要。本作业给出可行近似：
- Linear 权重：`N(0, 2/(din + dout))`，截断到 `[-3σ, 3σ]`
- Embedding：`N(0, 1)`，截断到 `[-3, 3]`
- RMSNorm：1
使用 `torch.nn.init.trunc_normal_` 初始化截断正态。

#### 3.4.2 Linear 模块
Linear 层是基础构件。实现自定义 `Linear` 类，继承 `torch.nn.Module`，执行线性变换 `y = W x`，不含 bias（与多数现代 LLM 一致）。

**题目 (linear)：实现 Linear（1 分）**  
交付：实现 `Linear`，接口与 `nn.Linear` 类似但无 bias。推荐：
```python
def __init__(self, in_features, out_features, device=None, dtype=None)
def forward(self, x: torch.Tensor) -> torch.Tensor
```
要求：
- 继承 `nn.Module` 并调用父类构造
- 参数存为 `W`（非转置），用 `nn.Parameter`
- 不使用 `nn.Linear` 或 `nn.functional.linear`
- 初始化用上述截断正态

测试：实现适配器 `[adapters.run_linear]` 以载入给定权重，可用 `Module.load_state_dict`，再运行 `uv run pytest -k test_linear`。

#### 3.4.3 Embedding 模块
Transformer 首层是 embedding，将 token ID 映射到 `d_model` 维向量。实现自定义 `Embedding`（继承 `nn.Module`，不得用 `nn.Embedding`）。`forward` 应通过索引 `shape (vocab_size, d_model)` 的矩阵，输入 `LongTensor` 形状 `(batch_size, sequence_length)`，输出 `(batch_size, sequence_length, d_model)`。

**题目 (embedding)：实现 Embedding（1 分）**  
交付：实现 `Embedding`，接口与 `nn.Embedding` 类似：
```python
def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None)
def forward(self, token_ids: torch.Tensor) -> torch.Tensor
```
要求：
- 继承 `nn.Module` 并调用父类构造
- embedding 矩阵用 `nn.Parameter`，`d_model` 为最后一维
- 不使用 `nn.Embedding` 或 `nn.functional.embedding`
- 初始化用截断正态

测试：实现适配器 `[adapters.run_embedding]`，运行 `uv run pytest -k test_embedding`。

### 3.5 Pre-Norm Transformer Block
每个 Transformer block 有两个子层：多头自注意力与按位置前馈网络 [Vaswani et al., 2017 §3.1]。原始 Transformer 使用“post-norm”（子层输出后 LayerNorm）；大量工作发现将层归一化移到子层输入并在最后再加一次可提升稳定性 [Nguyen & Salazar, 2019; Xiong et al., 2020]，如图 2 所示。每个子层输出与输入做残差相加 [Vaswani et al., 2017 §5.4]。直观上，pre-norm 让从输入 embedding 到最终输出有一条不经归一化的“残差流”，有助于梯度传播，现已成为主流（GPT-3、LLaMA、PaLM 等）。

#### 3.5.1 RMSNorm
原始 Transformer 用 LayerNorm [Ba et al., 2016]；我们采用 RMSNorm [Zhang & Sennrich, 2019 式 4]。给定激活向量 `a ∈ R^{d_model}`，RMSNorm 对每个分量 `ai` 做：
```
RMSNorm(ai) = ai / RMS(a) * gi
RMS(a) = sqrt( (1/d_model) * sum_i a_i^2 + eps )
```
`gi` 是可学习的 gain（共 `d_model` 个），`eps` 超参通常设 1e-5。为防溢出，先将输入 upcast 到 `torch.float32` 再做平方。大致流程：
```python
in_dtype = x.dtype
x = x.to(torch.float32)
# 计算 RMSNorm
result = ...
return result.to(in_dtype)
```

**题目 (rmsnorm)：实现 RMSNorm（1 分）**  
交付：实现 `RMSNorm` 模块。推荐：
```python
def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None)
def forward(self, x: torch.Tensor) -> torch.Tensor
```
输入形状 `(batch_size, sequence_length, d_model)`，输出同形。记得先 upcast 到 float32，最后转回原 dtype。测试：实现适配器 `[adapters.run_rmsnorm]`，运行 `uv run pytest -k test_rmsnorm`。

#### 3.5.2 按位置前馈网络
原始 Transformer 前馈为两层线性+ReLU，内部维度通常是输入的 4 倍。现代 LLM 常用另一个激活并加入 gating。我们实现 Llama 3、Qwen 2.5 等采用的 SwiGLU：SiLU（Swish）激活 + GLU gating，且不使用 bias（与 PaLM、LLaMA 等一致）。

SiLU/Swish [Hendrycks & Gimpel, 2016; Elfwing et al., 2017]：
```
SiLU(x) = x * sigmoid(x) = x / (1 + e^{-x})
```
GLU [Dauphin et al., 2017]：
```
GLU(x, W1, W2) = sigmoid(W1 x) ⊙ (W2 x)
```
SwiGLU 组合：
```
FFN(x) = W2( SiLU(W1 x) ⊙ (W3 x) )
```
其中 `x ∈ R^{d_model}`，`W1, W3 ∈ R^{d_ff × d_model}`，`W2 ∈ R^{d_model × d_ff}`，通常 `d_ff ≈ (8/3) * d_model`。
Shazeer [2020] 实验表明 SwiGLU 优于 ReLU/SiLU（无 gating）。这里可用 `torch.sigmoid` 以保证数值稳定。

**题目 (positionwise_feedforward)：实现按位置前馈（2 分）**  
交付：实现 SwiGLU 前馈（SiLU + GLU）。设置 `d_ff ≈ (8/3) * d_model`，并确保内部维度是 64 的倍数以利用硬件。测试：实现适配器 `[adapters.run_swiglu]`，运行 `uv run pytest -k test_swiglu`。

#### 3.5.3 相对位置编码（RoPE）
为注入位置信息，我们实现 Rotary Position Embeddings（RoPE；Su et al., 2021）。对位置 i 的 query `q(i) = W_q x(i) ∈ R^d`，应用成对旋转矩阵 `R_i`，得到 `q'(i) = R_i q(i) = R_i W_q x(i)`。`R_i` 按角度 `θ_{i,k} = i / Θ^{(2k-2)/d}` 旋转每对维度 `q_{2k-1:2k}`（k=1..d/2）。因此 `R_i` 是 d×d 的块对角矩阵，每块为：
```
R_i^k = [[cos θ_{i,k}, -sin θ_{i,k}],
         [sin θ_{i,k},  cos θ_{i,k}]]
```
无需显式构造完整矩阵，可利用性质高效实现。我们只关心序列内部的相对旋转，cos/sin 可跨层、跨 batch 复用。可在 `__init__` 预计算 2d 的 cos/sin buffer，并用 `self.register_buffer(..., persistent=False)`（不需要学习）。对 keys 同样旋转（用其位置 j 的 `R_j`），对 values 不旋转。头维可视为 batch 维度，每个头应用相同旋转。

**题目 (rope)：实现 RoPE（2 分）**  
交付：实现 `RotaryPositionalEmbedding`。推荐接口：
```python
def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None)
def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor
```
要求：
- `x` 形状 `(..., seq_len, d_k)`，可有任意前置批维；`token_positions` 形状 `(..., seq_len)` 指定序列位置。
- 使用位置索引切片预计算的 cos/sin。
- 返回同形张量。
测试：实现适配器 `[adapters.run_rope]`，运行 `uv run pytest -k test_rope`。

#### 3.5.4 Scaled Dot-Product Attention
先回顾 softmax：将未归一化得分向量转成分布
```
softmax(v)_i = exp(v_i) / sum_j exp(v_j)
```
为数值稳定，可在每个轴减去该轴最大值；softmax 对加常数不变。之后 Attention 定义为：
```
Attention(Q, K, V) = softmax( Q K^T / sqrt(d_k) ) V
```
其中 Q ∈ R^{n×d_k}, K ∈ R^{m×d_k}, V ∈ R^{m×d_v}。

**掩码**：可用 bool 掩码 M ∈ {True, False}^{n×m} 指示 query i 能否看到 key j。约定 True 表示允许注意。实现上，在 softmax 前对 mask=False 的位置加 `-inf`。

**题目 (softmax)：实现 softmax（1 分）**  
交付：编写函数，对输入张量的第 i 维做 softmax，使用减最大值的稳定技巧。输出形状与输入相同。测试：实现适配器 `[adapters.run_softmax]`，运行 `uv run pytest -k test_softmax_matches_pytorch`。

**题目 (scaled_dot_product_attention)：实现 Scaled Dot-Product Attention（5 分）**  
交付：实现注意力函数，支持 Q/K 形状 `(batch_size, ..., seq_len, d_k)`，V 形状 `(batch_size, ..., seq_len, d_v)`，`...` 为任意批样式维。输出形状 `(batch_size, ..., seq_len, d_v)`（注意公式给出的 n×d_v，对每个 query 位置都有输出）。支持可选 bool mask 形状 `(seq_len, seq_len)`；mask=True 的注意力概率和为 1，mask=False 的为 0。测试：实现适配器 `[adapters.run_scaled_dot_product_attention]`，运行：
- `uv run pytest -k test_scaled_dot_product_attention`
- `uv run pytest -k test_4d_scaled_dot_product_attention`

#### 3.5.5 因果多头自注意力
多头注意力定义：
```
MultiHead(Q,K,V) = Concat(head1,...,headh)
head_i = Attention(Q_i, K_i, V_i)
```
Decoder-only 自注意力：
```
MultiHeadSelfAttention(x) = W_O * MultiHead(W_Q x, W_K x, W_V x)
```
参数：`W_Q, W_K, W_V ∈ R^{h d_k × d_model}`，`W_O ∈ R^{d_model × h d_v}`。按头切分输出维度。通常三次矩阵乘完成 Q/K/V 投影（进阶可合并为一次大矩阵）。

**因果掩码**：防止模型看到未来 token。对长度 n 序列，位置 i 只能关注 j ≤ i。可用 `torch.triu` 或比较索引构造上三角 False 的 mask，并复用前述注意力的 mask 支持。

**RoPE 应用**：对 Q、K 应用 RoPE，不对 V。头维视为批维，对每个头应用相同旋转。

**题目 (multihead_self_attention)：实现因果多头自注意力（5 分）**  
交付：实现模块，参数：
- `d_model`: 输入维度
- `num_heads`: 头数，设 `d_k = d_v = d_model / num_heads`
测试：实现适配器 `[adapters.run_multihead_self_attention]`，运行 `uv run pytest -k test_multihead_self_attention`。

### 3.6 完整 Transformer LM

#### 3.6.1 Transformer Block
Block 结构（图 2）：
```
y = x + MultiHeadSelfAttention(RMSNorm(x))
z = y + FeedForward(RMSNorm(y))
```

**题目 (transformer_block)：实现 Transformer block（3 分）**  
交付：实现 pre-norm block，参数：
- `d_model`
- `num_heads`
- `d_ff`
测试：实现适配器 `[adapters.run_transformer_block]`，运行 `uv run pytest -k test_transformer_block`。

#### 3.6.2 Transformer LM
整体流程（图 1）：输入 ID → token embedding → `num_layers` blocks → 最终 RMSNorm → 输出线性层得到 logits。按 §3.1、§3.5 说明实现。

**题目 (transformer_lm)：实现 Transformer LM（3 分）**  
交付：实现 LM，至少支持：
- `vocab_size`
- `context_length`
- `num_layers`
- block 的各参数
测试：实现适配器 `[adapters.run_transformer_lm]`，运行 `uv run pytest -k test_transformer_lm`。

#### 3.6.3 资源核算（FLOPs/参数）
Transformer 主要开销是矩阵乘。规则：A∈R^{m×n}, B∈R^{n×p}，乘法 2mnp FLOPs。写出各模块矩阵乘并汇总。

**题目 (transformer_accounting)：Transformer 资源核算（5 分）**
(a) GPT-2 XL 配置：  
`vocab_size=50,257, context_length=1024, num_layers=48, d_model=1600, num_heads=25, d_ff=6400`。问：参数量多少？若用 float32，加载模型需多少内存？  
交付：1–2 句话。

(b) 列出一次前向所需的矩阵乘及总 FLOPs，假设输入序列长度 = `context_length`。  
交付：矩阵乘列表 + 总 FLOPs。

(c) 哪些部分 FLOPs 占比最高？  
交付：1–2 句话。

(d) 重复 (b) 对 GPT-2 small (12L, d=768, 12 heads)、medium (24L, d=1024, 16 heads)、large (36L, d=1280, 20 heads)。随着模型变大，各组件 FLOPs 占比如何变化？  
交付：每模型给出组件 FLOPs 占比 + 1–2 句描述。

(e) 将 GPT-2 XL 的 context_length 提到 16,384，总 FLOPs 如何变化？各组件占比如何变化？  
交付：1–2 句话。

---

## 4 训练 Transformer LM
已有 tokenizer 和模型，接下来实现训练所需的损失、优化器、训练循环。

### 4.1 交叉熵损失
LM 定义分布 `p_θ(x_{i+1} | x_{1:i})`。给长度 m+1 的序列，i=1..m，标准交叉熵（负对数似然）：
```
ℓ(θ; D) = (1 / (|D| m)) ∑_{x∈D} ∑_{i=1}^m -log p_θ(x_{i+1} | x_{1:i})
```
Transformer 产生 logits `o_i ∈ R^{vocab_size}`，对应：
```
p(x_{i+1}|x_{1:i}) = softmax(o_i)[x_{i+1}] = exp(o_i[x_{i+1}]) / sum_a exp(o_i[a])
```

实现交叉熵需注意数值稳定：减去最大值，能约掉 log/exp 时要约掉，支持任意前置 batch 维并对 batch 求平均（batch 维放在 vocab 维之前）。

**题目 (cross_entropy)：实现 Cross Entropy（1 分）**  
交付：编写函数，输入 logits `o_i` 与 targets `x_{i+1}`，输出交叉熵 `ℓ_i`，按上述稳定性处理，返回跨 batch 的平均。测试：实现适配器 `[adapters.run_cross_entropy]`，运行 `uv run pytest -k test_cross_entropy`。

**Perplexity**：评估时常报困惑度。长度 m 序列，损失为 `ℓ_1..ℓ_m`：
```
perplexity = exp( (1/m) * ∑_{i=1}^m ℓ_i )
```

### 4.2 SGD 优化器
最简单优化器 SGD：初始化 θ_0，步长 α_t，batch B_t：
```
θ_{t+1} = θ_t - α_t ∇L(θ_t; B_t)
```

#### 4.2.1 在 PyTorch 中实现 SGD
自定义优化器需继承 `torch.optim.Optimizer`，实现：
- `__init__(self, params, ...)`：调用基类构造存储参数，可添加超参 defaults。
- `step(self, closure=None)`：遍历 param_groups 和参数 p，基于 `p.grad` 原地更新 `p.data`，并维护状态 `self.state[p]`。

示例：学习率随步数衰减的 SGD（lr / sqrt(t+1)）。代码展示了如何访问 group 超参、参数状态、梯度，以及可选 closure。

典型训练循环：
```python
weights = torch.nn.Parameter(5 * torch.randn((10, 10)))
opt = SGD([weights], lr=1)
for t in range(100):
    opt.zero_grad()
    loss = (weights**2).mean()
    loss.backward()
    opt.step()
```

**题目 (learning_rate_tuning)：调学习率（1 分）**  
运行上述 SGD 示例，用 lr=1, 1e1, 1e2, 1e3，各训练 10 步。观察损失是更快下降、较慢，还是发散？  
交付：1–2 句话描述观察。

### 4.3 AdamW
现代 LLM 常用 Adam 变体；我们用 AdamW [Loshchilov & Hutter, 2019]，在 Adam 上解耦权重衰减。AdamW 维护一阶、二阶动量，每步更新：
```
m = β1 m + (1-β1) g
v = β2 v + (1-β2) g^2
α_t = α * sqrt(1 - β2^t) / (1 - β1^t)
θ = θ - α_t * m / (sqrt(v) + ε)
θ = θ - α λ θ   # 权重衰减
```
`t` 从 1 开始。典型 β1,β2 为 (0.9,0.999)；LLM（LLaMA/GPT-3）常用 (0.9,0.95)；ε ~ 1e-8，λ 为 weight decay。每个参数都有自己的 m,v 状态，需额外内存。

**题目 (adamw)：实现 AdamW（2 分）**  
交付：实现 AdamW 继承 `torch.optim.Optimizer`，`__init__` 接收 α、β1、β2、ε、λ，使用 `self.state[p]` 保存动量，按算法更新。测试：实现适配器 `[adapters.get_adamw_cls]`，运行 `uv run pytest -k test_adamw`。

**题目 (adamwAccounting)：AdamW 训练资源核算（2 分）**
(a) 计算 AdamW 的峰值内存，占比拆为：参数、激活、梯度、优化器状态。用 batch_size、模型超参（`vocab_size, context_length, num_layers, d_model, num_heads`，设 `d_ff = 4 * d_model`）表示。激活只考虑：RMSNorm；MHA 子层的 QKV 投影、QK^T、softmax、加权 V、输出投影；FF 的 W1、SiLU、W2；最终 RMSNorm；输出 embedding；logits 上的交叉熵。  
交付：各项的代数式 + 总和。

(b) 将 (a) 代入 GPT-2 XL，得到仅依赖 batch_size 的表达式 `a * batch_size + b`，问 80GB 内最大 batch_size？  
交付：该表达式及最大 batch。

(c) 一步 AdamW 需多少 FLOPs？  
交付：代数式 + 简要说明。

(d) NVIDIA A100 理论 19.5 TFLOP/s（float32）。假设 MFU=50%，单卡训练 GPT-2 XL 400K 步，batch=1024，前向 FLOPs 见 3.6.3，反向 FLOPs 是前向的 2 倍（Kaplan/Hoffmann 假设）。需多少天？  
交付：天数 + 简要说明。

### 4.4 学习率调度
训练中最佳 lr 往往随时间变化。我们实现 LLaMA 使用的余弦退火带 warmup：给定当前步 t、α_max、α_min、warmup 步 T_w、退火步 T_c：
- 若 t < T_w：`α_t = (t / T_w) * α_max`
- 若 T_w ≤ t ≤ T_c：`α_t = α_min + 0.5 * (1 + cos((t-T_w)/(T_c-T_w) * π)) * (α_max - α_min)`
- 若 t > T_c：`α_t = α_min`

**题目 (learning_rate_schedule)：实现 cosine lr 调度（带 warmup）**  
交付：函数输入 t, α_max, α_min, T_w, T_c，返回 α_t。实现适配器 `[adapters.get_lr_cosine_schedule]`，运行 `uv run pytest -k test_get_lr_cosine_schedule`。

### 4.5 梯度裁剪
为防极大梯度导致训练不稳，可在反向后、优化器步前裁剪梯度范数：对整体梯度 g，若 `||g||_2 > M`，则按 `g ← g * (M / (||g||_2 + ε))` 缩放（ε=1e-6），否则不变。

**题目 (gradient_clipping)：实现梯度裁剪（1 分）**  
交付：函数接收参数列表与最大 L2 范数，原地修改每个梯度；ε=1e-6。实现适配器 `[adapters.run_gradient_clipping]`，运行 `uv run pytest -k test_gradient_clipping`。

---

## 5 训练循环
现在把数据（已 tokenize）、模型、优化器组装到主训练脚本。建议支持通过命令行配置超参，方便多次实验。

### 5.1 数据加载
已 tokenize 的数据是单个 token 序列 `x = (x1...xn)`，通常把多文档连接并用 `<|endoftext|>` 作为分隔。dataloader 将其切成批次：每批包含 B 条长度 m 的序列及对应的下一 token 目标，形状均 `(batch_size, context_length)`。

训练方便之处：任意 1 ≤ i < n-m 均可采样；序列等长，无需 padding；可不全量读入，便于大数据集。

**题目 (data_loading)：实现数据加载（2 分）**  
交付：函数输入 numpy 整数数组 `x`（token IDs）、`batch_size`、`context_length`、PyTorch 设备字符串（如 'cpu'/'cuda:0'/'mps'），输出一对张量 `(inputs, targets)`，形状 `(batch_size, context_length)`，放在指定设备。测试：实现适配器 `[adapters.run_get_batch]`，运行 `uv run pytest -k test_get_batch`。

> **低资源/降规模提示：CPU 或 Apple Silicon 数据加载**  
> 若在 cpu/mps 上训练，数据需移到对应设备。mps 设备字符串为 `'mps'`。大数据无法放内存时，可用 `np.memmap` 或 `np.load(..., mmap_mode='r')` 以惰性加载，注意 dtype 要匹配；采样时检查值域不超词表。

### 5.2 Checkpoint
训练中需保存/恢复：模型权重、优化器状态（如 AdamW 动量）、当前步数。PyTorch 支持 `state_dict()`/`load_state_dict()`；用 `torch.save(obj, path_or_fileobj)` 保存任意包含张量和 Python 对象的结构（常用 dict），用 `torch.load` 读取。

**题目 (checkpointing)：实现模型 checkpoint（1 分）**  
交付：实现：
```python
def save_checkpoint(model, optimizer, iteration, out):
    ...
def load_checkpoint(src, model, optimizer):
    ...
```
保存/加载模型、优化器状态与迭代步，`load_checkpoint` 返回保存的迭代号。测试：实现适配器 `[adapters.run_save_checkpoint]` 与 `[adapters.run_load_checkpoint]`，运行 `uv run pytest -k test_checkpointing`。

### 5.3 训练脚本
将所有组件串起来，建议脚本支持：
- 配置模型与优化器超参
- 用 `np.memmap` 高效加载大规模 train/val
- 支持 checkpoint 路径
- 定期记录 train/val 性能（控制台或 wandb 等）

**题目 (training_together)：整合训练（4 分）**  
交付：编写训练脚本，实现上述功能。

---

## 6 文本生成
训练后需能从模型生成文本。LM 输出每个位置的 logits `(seq_len, vocab_size)`，需 softmax 得到分布。

**解码流程**：给定前缀（prompt） token 序列，模型输出下一词分布，采样得到 `x_{t+1}`，将其追加后继续，直到生成 `<|endoftext|>` 或达到最大生成长度。

**温度缩放**：softmax 可加温度 τ：
```
softmax(v, τ)_i = exp(v_i / τ) / sum_j exp(v_j / τ)
```
τ→0 近似取最大值。

**Top-p（nucleus）采样**：给定概率分布 q，找最小集合 V(p) 使 ∑_{j∈V(p)} q_j ≥ p，仅在 V(p) 上归一化并采样，截断低概率词。实现时先对概率排序并累加至阈值。

**题目 (decoding)：实现解码（3 分）**  
交付：实现解码函数，支持：
- 输入 prompt 生成补全，直到 `<|endoftext|>` 或最大长度
- 温度缩放
- top-p 采样

---

## 7 实验
动手实验是理解 Transformer 的最好方式。记录实验、损失曲线（步数与墙钟时间）。可用 wandb 等日志工具。

**题目 (experiment_log)：实验记录（3 分）**  
交付：实验跟踪代码 + 实验日志（列出尝试与曲线）。

### 7.2 TinyStories
从简单数据集 TinyStories 开始。示例参见讲义。基础超参（可调）：
- `vocab_size=10000`
- `context_length=256`
- `d_model=512`
- `d_ff=1344`（≈ 8/3 d_model，64 对齐）
- RoPE θ=10000
- 层数/头数：4 层，16 头（约 17M 非 embedding 参数）
- 总 tokens 处理量：327,680,000（batch × steps × context_length）

需调的超参：学习率、warmup、AdamW β1/β2/ε、weight decay。参考 Kingma & Ba [2015]。

将 tokenizer 训练好、数据 tokenize 后，跑训练循环。正确高效实现下，上述配置在 1×H100 约 30–40 分钟。若远超，检查数据加载、checkpoint、验证是否成瓶颈，确保操作 batched。

> **调试技巧**  
> - 先过拟合单个 minibatch，确认实现正确。  
> - 断点检查中间张量形状。  
> - 监控激活/权重/梯度范数，防爆炸/消失。

**题目 (learning_rate)：调学习率（3 分，需 4 H100 小时）**
(a) 对学习率做超参搜索，报告学习曲线与最终损失（或发散）。  
交付：多组 lr 的曲线 + 搜索策略说明。  
交付：在 TinyStories 上验证损失 ≤ 1.45 的模型。

> **低资源/降规模提示：CPU/MPS 少步训练**  
> 若在 cpu/mps，缩减总 tokens 至 40,000,000，目标验证损失放宽到 2.00。示例：batch 32 × 5000 步 × 256 = 40,960,000 tokens，M3 Max 上 cpu 约 1h22m，mps 约 36m，5000 步验证损失 1.80。  
> - 调整余弦调度使最小 lr 在终止步达到。  
> - mps 不要开启 TF32（`torch.set_float32_matmul_precision('high')`），会导致不稳定。  
> - 可用 `torch.compile` 加速：cpu 用默认，mps 用 `backend="aot_eager"`（Inductor 暂不支持）。

(b) “最佳 lr 在稳定边缘” 的经验：提升 lr 直到发散，分析与最佳 lr 的关系。  
交付：包含至少一条发散曲线的多组 lr 曲线 + 分析。

### 7.3 Batch Size 实验
批大小影响效率与收敛。尝试从 1 到显存上限的多种 batch（含常见 64、128），必要时重新调 lr。

**题目 (batch_size_experiment)：批大小变动（1 分，2 H100 小时）**  
交付：不同 batch 的曲线；如需，重新调优 lr。  
交付：几句话总结 batch 对训练的影响。

### 7.4 文本生成
用解码器 + 训练好的 checkpoint 生成文本。调节温度、top-p 以提升流畅度。参考示例输出，至少 256 tokens 或到 `<|endoftext|>`。

**题目 (generate)：生成文本（1 分）**  
交付：模型生成的文本（≥256 tokens 或遇到 `<|endoftext|>`）+ 简短点评流畅度，并指出至少两个影响好坏的因素（如温度、top-p、模型规模、训练步数等）。

### 7.5 消融与架构改动
通过改动架构观察行为。

**消融 1：去掉 RMSNorm**  
去掉所有 RMSNorm，使用先前最佳 lr 训练。能否通过降低 lr 稳定？

**题目 (layer_norm_ablation)：移除 RMSNorm（1 分，1 H100 小时）**  
交付：无 RMSNorm 的曲线；以及调到最佳 lr 的曲线。  
交付：几句评论 RMSNorm 影响。

**消融 2：post-norm vs pre-norm**  
将 pre-norm block 改成 post-norm（原始 Transformer）：
```
z = RMSNorm(x + MHA(x))
y = RMSNorm(z + FFN(z))
```

**题目 (pre_norm_ablation)：post-norm 训练（1 分，1 H100 小时）**  
交付：post-norm 与 pre-norm 曲线对比。

**消融 3：位置编码**  
去掉 RoPE（NoPE），比较性能。理论上因果掩码的 decoder-only 可推断位置，但需实测。

**题目 (no_pos_emb)：移除位置编码（1 分，1 H100 小时）**  
交付：RoPE vs 无位置编码的曲线。

**消融 4：SwiGLU vs SiLU**  
比较有无 GLU gating。SiLU 版本设 `d_ff = 4 * d_model` 以大致匹配参数量。

**题目 (swiglu_ablation)：SwiGLU vs SiLU（1 分，1 H100 小时）**  
交付：两者曲线 + 简短讨论。

> **低资源/降规模提示：资源有限时在 TinyStories 上做改动**  
> OpenWebText 训练很久，如 GPU 有限，可在 TinyStories 上用验证损失评估改动。

### 7.6 OpenWebText 实验
迁移到更大、更噪声的 web 语料 OpenWebText。示例参见讲义。可能需要重新调 lr、batch。

**题目 (main_experiment)：OpenWebText 训练（2 分，3 H100 小时）**  
交付：OpenWebText 上的学习曲线；对比 TinyStories 的损失并解释差异含义。  
交付：OpenWebText LM 的生成文本与流畅度讨论；为何相同模型/算力下质量更差？

### 7.7 自主改进 + 排行榜
遵循排行榜规则（≤1.5 H100 小时，数据限提供的 OpenWebText，其余自由），可参考 Llama3/Qwen2.5 等公开改进，或社区 speedrun（如权重 tying 等）。

**题目 (leaderboard)：排行榜（6 分，10 H100 小时）**  
交付：在 1.5 小时墙钟内的验证损失、带时间轴的曲线、所做改动描述。需优于 naive 基线损失 5.0。向 https://github.com/stanford-cs336/assignment1-basics-leaderboard 提交 PR。

---