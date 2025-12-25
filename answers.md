# 作业回答笔记

## 2.1 Unicode 标准（unicode1）
- (a) `chr(0)` 是空字符（NUL），显示为空。
- (b) `repr` 会显示转义序列 `'\x00'`，直接 `print` 看起来像空白，因为 NUL 不可见。
- (c) 嵌在字符串里会作为一个不可见的分隔符存在：表达式结果包含该字节，`repr` 会露出 `\x00`，打印时看起来只是多了一个看不见的字符。

## 2.2 Unicode 编码（unicode2）
- (a) UTF-8 对英文/常见字符更短且与 ASCII 兼容，平均字节更少，训练词表固定为 0–255 更自然；UTF-16/32 平均长度更大且有大小端差异。
- (b) 它逐字节单独解码，打破了多字节编码边界，遇到多字节字符会报错或得到错误字符，例如 `b"\xe6\x97\xa5"`（“日”的 UTF-8）会被拆开逐字节解码而失败。
- (c) 例如字节序列 `b"\xc0\xaf"`（过长编码）不是合法 UTF-8，解码会失败或被替换为 U+FFFD。

## 3.4.2 Linear（实现笔记）
- 我们实现了一个无 bias 的 `Linear`：参数 `W` 形状为 `(d_out, d_in)`，前向用 `torch.einsum("... i, o i -> ... o", x, W)` 得到 `(..., d_out)`。
- 单测 `test_linear` 会提供参考权重，所以在 `tests/adapters.py::run_linear` 里直接把 `layer.W.data` 覆盖为给定权重再前向。

## 3.4.3 Embedding（实现笔记）
- `Embedding` 本质是查表：参数 `weight` 形状 `(vocab_size, d_model)`，输入 `token_ids` 形状 `(...,)`，输出就是 `weight[token_ids]`，形状 `(..., d_model)`。
- 单测 `test_embedding` 同样会提供参考权重，所以在 `tests/adapters.py::run_embedding` 里覆盖 `emb.weight.data` 再前向。

## 3.5.1 RMSNorm（实现笔记）
- 对每个位置的向量 `x[..., :]`，计算 \(rms=\sqrt{mean(x^2)+\epsilon}\)，输出 \(y = x/rms \cdot g\)，其中 `g` 是可学习的 `weight`（长度为 `d_model`）。
- 为数值稳定，按讲义要求：先把 `x` 转为 `float32` 做平方/均值/开方，最后再转回原 dtype。

## 3.5.4 softmax（实现笔记）
- 为数值稳定，先对指定维度减去该维度的最大值：`x_shifted = x - max(x)`；因为 softmax 对“加同一个常数”不敏感，但减最大值能避免 `exp` 溢出。
- 然后 `exp`、求和、再除：`exp(x_shifted) / sum(exp(x_shifted))`。

## 3.5.2 SiLU（实现笔记）
- SiLU/Swish：对每个元素做 \( \mathrm{SiLU}(x) = x \cdot \sigma(x) \)，其中 \(\sigma\) 是 sigmoid。

## 3.5.2 SwiGLU / 位置前馈（实现笔记）
- **区别**：SiLU 是“激活函数”（无参数）；SwiGLU 是一个“前馈模块结构”（有参数 W1/W2/W3），里面用 SiLU 再加一个门控分支。
- **公式**：\( \mathrm{FFN}(x)=W_2(\mathrm{SiLU}(W_1x)\odot(W_3x)) \)。其中 \(\odot\) 是逐元素乘法，`W3x` 起到“门控/开关”作用。

## 3.5.4 Scaled Dot-Product Attention（实现笔记）
- **公式**：\(\mathrm{Attn}(Q,K,V)=\mathrm{softmax}(QK^T/\sqrt{d_k})V\)。
- **形状**：`Q(..., q, d_k)`, `K(..., k, d_k)`, `V(..., k, d_v)` → `scores(..., q, k)` → `out(..., q, d_v)`。
- **mask**：`mask=True` 表示允许注意；实现上对 `mask=False` 的位置把 `scores` 置为 `-inf`，softmax 后概率变 0。若某行全 False，会全 `-inf` 导致 softmax NaN，所以这类行我们把 `scores` 改成 0 并在 softmax 后把概率乘回 mask，得到全 0。

## 3.5.3 RoPE（实现笔记）
- 对每对维度 `(2j, 2j+1)` 做 2D 旋转：用位置 `pos` 计算角度 `pos * inv_freq[j]`，得到 `cos/sin`，再做
  `out_even = even*cos - odd*sin`，`out_odd = even*sin + odd*cos`。
- `token_positions` 允许是任意形状 `(..., seq)`，会用来索引预计算的 `cos/sin` 表，从而避免每次前向都重新算三角函数。

## 3.5.5 Multi-Head Self-Attention（带 RoPE 版本的要点）
- 先用大矩阵一次性投影得到 `Q/K/V`：`(..., seq, d_model)`，再切成 `(..., heads, seq, d_head)`。
- **只对 Q、K 做 RoPE**（V 不做）：`Qh = RoPE(Qh, pos)`，`Kh = RoPE(Kh, pos)`，其中 `pos` 会从 `(..., seq)` 扩展到 `(..., heads, seq)` 以广播到每个 head。
- 然后对每个 head 调用 SDPA（带因果 mask），得到 `(..., heads, seq, d_head)`，再拼回 `(..., seq, d_model)`，最后做输出投影。

## 3.6.1 Transformer Block（实现笔记）
- Pre-norm 结构（图 2）两行就够记：  
  `y = x + MHA(RMSNorm(x))`  
  `z = y + FFN(RMSNorm(y))`
- 其中 MHA 用 RoPE + 因果 mask；FFN 用 SwiGLU；残差保证输入输出维度都是 `d_model`。

## 3.6.2 Transformer LM（实现笔记）
- 形状流：`token_ids (B,S)` → `token_embeddings (B,S,d_model)` → `num_layers` 个 block → `ln_final` → `lm_head` → `logits (B,S,vocab_size)`。
- `context_length` 是最大支持的序列长度；输入序列可以更短（truncated test）。

## 3.6.3 资源核算（FLOPs/参数）（transformer_accounting）
- **本作业实现的核算假设**：
  - 无 bias（`LinearNoBias`），RoPE 无可训练位置参数；`RMSNorm` 只有 `weight`（长度 `d_model`）。
  - FFN 是 SwiGLU：`W1(d_ff×d)`, `W3(d_ff×d)`, `W2(d×d_ff)`（共 3 个矩阵）。
  - FLOPs 只按矩阵乘：\(A\in R^{m\times n},B\in R^{n\times p}\Rightarrow 2mnp\)；忽略 softmax / SiLU / RMSNorm 等逐元素开销。

- **(a) GPT-2 XL 参数量 & float32 内存**（`V=50257, S=1024, L=48, d=1600, h=25, d_ff=6400`）
  - **参数量公式**：  
    - token embedding：\(Vd\)  
    - 每层：MHA \(4d^2\)（Q/K/V/O） + FFN \(3dd_{ff}\)（W1/W3/W2） + RMSNorm \(2d\)（ln1/ln2）  
    - 最终 RMSNorm：\(d\)  
    - lm_head：\(Vd\)  
    - 总计：\(\text{params}=2Vd + L(4d^2+3dd_{ff}+2d)+d\)
  - **代入数值**：\(\approx 2{,}127{,}057{,}600\)（约 **2.13B**）  
  - **float32 内存**：\(\text{params}\times 4\) bytes \(\approx 8.51\) GB（约 **7.92 GiB**）

- **(b) 一次前向（序列长 = S）的矩阵乘 & 总 FLOPs**（batch=1 口径；batch 只会整体线性放大）
  - **每层矩阵乘列表**：
    - Q/K/V 投影：`(S×d) @ (d×d)` ×3 → \(6Sd^2\)
    - 输出投影：`(S×d) @ (d×d)` → \(2Sd^2\)
    - 注意力分数（按 head 汇总）：`(S×d_h) @ (d_h×S)` → \(2S^2d\)
    - 加权 V（按 head 汇总）：`(S×S) @ (S×d_h)` → \(2S^2d\)
    - FFN：`(S×d)@(d×d_ff)` ×2 + `(S×d_ff)@(d_ff×d)` ×1 → \(6Sdd_{ff}\)
  - **每层合计**：\(8Sd^2 + 4S^2d + 6Sdd_{ff}\)
  - **lm_head（一次）**：`(S×d) @ (d×V)` → \(2SdV\)
  - **总 FLOPs**：\(L(8Sd^2 + 4S^2d + 6Sdd_{ff}) + 2SdV\)
  - **GPT-2 XL（S=1024）代入**：总 FLOPs \(\approx 4.513\times 10^{12}\)

- **(c) 哪些部分 FLOPs 最高？（GPT-2 XL，S=1024）**
  - 以矩阵乘计，**FFN**占比最高（约 **66.9%**），其次是投影（约 **22.3%**），注意力的 \(S^2d\) 两项约 **7.1%**，lm_head 约 **3.7%**。

- **(d) GPT-2 small/medium/large（假设同 S=1024、V=50257，且 d_ff=4d）组件占比**
  - **small (12L, d=768)**：proj **16.58%** / attn **11.06%** / ffn **49.75%** / head **22.61%**
  - **medium (24L, d=1024)**：proj **19.96%** / attn **9.98%** / ffn **59.87%** / head **10.20%**
  - **large (36L, d=1280)**：proj **21.40%** / attn **8.56%** / ffn **64.20%** / head **5.84%**
  - **趋势**：在固定 `context_length` 下，`d` 越大，\(Sd^2\) 与 \(Sdd_{ff}\)（近似 \(Sd^2\)）涨得更快，注意力 \(S^2d\) 的占比会相对下降；lm_head 占比也会下降（层数/层内计算变多）。

- **(e) GPT-2 XL 把 S 从 1024 提到 16,384**
  - **总 FLOPs 放大约** \(33.13\times\)（不是 16×，因为注意力项是 \(O(S^2)\)）
  - 组件占比从（S=1024）proj **22.30%** / attn **7.14%** / ffn **66.91%** / head **3.65%** 变为（S=16384）proj **10.77%** / attn **55.15%** / ffn **32.32%** / head **1.76%**：**注意力项变成主导**。

### 3.6.3 补充：容易混的点（Q/K/V/O、形状、常数 4/6/8 从哪来）
- **Q/K/V 是怎么从输入算出来的？**
  - 输入隐藏态：`X` 形状 `(B, S, d)`（每个 token 一条长度 d 的向量）
  - 三个线性层（无 bias）：`W_Q, W_K, W_V` 形状都是 `(d, d)`（我们实现用一次大投影到 d 维，再 reshape 切 heads）
  - 输出：`Q = X W_Q`, `K = X W_K`, `V = X W_V`，形状都还是 `(B, S, d)`；再 reshape 成 `(B, h, S, d_h)`（其中 `d_h = d/h`）

- **K 转置到底是什么？为什么要算 \(QK^\top\)？**
  - 单个 head 视角：`Q_h, K_h` 形状 `(S, d_h)`；所以 `K_h^T` 形状 `(d_h, S)`。
  - \(Q_hK_h^\top\) 得到 `(S, S)` 的分数矩阵：第 `(t,j)` 项就是第 t 个 token 的 `q_t` 与第 j 个 token 的 `k_j` 的点积（相似度）。
  - 直觉：这是在问“第 t 个 token 应该多关注第 j 个 token？”

- **“加权 V” 是什么？**
  - 先对每个 query（每一行）做 softmax 得到权重 `A`，形状 `(S, S)`，每行和为 1。
  - 输出（单 head）：`O_h = A V_h`，形状 `(S, d_h)`，等价于：\(o_t=\sum_j A[t,j]\cdot v_j\)（按权重把各位置的信息混合回来）。

- **qkvo 里的 O 是哪个 O？**
  - 注意力内部的输出（每 head）常写作 `O_h = A V_h`（形状 `(S, d_h)`）。
  - 多头拼回后，还会过一个“输出投影”矩阵（参数）：`W_O` 形状 `(d, d)`，把 `(S, d)` 再线性变换成 `(S, d)`，方便做残差 `x + attn_out`。

- **参数量里：为什么 MHA 是 \(4d^2\)，FFN 是 \(3dd_{ff}\)，RMSNorm 是 \(d\)？**
  - MHA：4 个 \(d\to d\) 线性层（Q/K/V/O）→ `4 * (d*d) = 4d^2`
  - SwiGLU-FFN：两条“上投影” \(d\to d_{ff}\)（W1/W3）+ 一条“下投影” \(d_{ff}\to d\)（W2）→ `d*d_ff + d*d_ff + d_ff*d = 3dd_ff`
  - RMSNorm：只有一个可训练向量 `weight`，形状 `(d,)` → `d`

- **FLOPs 里那些系数（8、4、6）怎么记？**
  - 统一规则：`(m×n)@(n×p)` 的矩阵乘 FLOPs = `2mnp`（乘加算 2）。
  - 每层：
    - 投影类（Q/K/V/O）：4 次 `(BS×d)@(d×d)` → `4 * 2 * BS * d * d = 8BSd^2`
    - 注意力两次大乘：`QK^T` 和 `A V` 两次 → `2 * 2 * BS * S * d = 4BS^2d`
    - SwiGLU-FFN：3 次矩阵乘 → `3 * 2 * BS * d * d_ff = 6BSdd_ff`
  - 最后 lm_head：1 次 `(BS×d)@(d×V)` → `2BSdV`

## 4.1 Cross Entropy（实现笔记）
- 对每个样本：\(\mathrm{CE} = \log\sum_j e^{z_j} - z_{y}\)，其中 `z` 是 logits，`y` 是正确类别。
- 数值稳定：先减去每行最大值 \(m\)，用 \(\log\sum e^{z} = m + \log\sum e^{z-m}\)（log-sum-exp trick）。
- 实现里用 `gather` 取 `z_y`，最后对 batch 求平均。

## 4.3 AdamW（实现笔记）
- **直觉**：Adam 用“动量”(m) 平滑梯度、用 “二阶动量”(v) 做自适应步长；AdamW 把 weight decay 从梯度里**解耦**出来，直接对参数做缩小/衰减。
- **公式**：  
  \(m \leftarrow \beta_1 m + (1-\beta_1) g\)  
  \(v \leftarrow \beta_2 v + (1-\beta_2) g^2\)  
  \(\alpha_t = \alpha \cdot \sqrt{1-\beta_2^t}/(1-\beta_1^t)\)（偏差校正，t 从 1 开始）  
  \(\theta \leftarrow \theta - \alpha_t \cdot m/(\sqrt{v}+\epsilon)\)  
  \(\theta \leftarrow \theta - \alpha \lambda \theta\)（decoupled weight decay）
- **形状/状态**：对每个参数张量 `p`（形状任意，如 `(d_out, d_in)`），都维护同形状的 `m`、`v`，以及标量 `step=t`（存在 `optimizer.state[p]` 里），所以优化器状态额外占用约 `2 * |p|` 个元素的内存。

## 4.4 余弦学习率调度（带 warmup）（实现笔记）
- **直觉**：前期先把学习率从 0 平滑升到 `max_lr`（避免一上来步子太大），之后用余弦形状慢慢降到 `min_lr`，再保持不变。
- **分段公式**（讲义定义，边界要注意）：  
  若 `it < T_w`：\(\alpha_t = (it/T_w)\alpha_{max}\)  
  若 `T_w \le it \le T_c`：\(\alpha_t=\alpha_{min}+\tfrac12(1+\cos(\tfrac{it-T_w}{T_c-T_w}\pi))(\alpha_{max}-\alpha_{min})\)  
  若 `it > T_c`：\(\alpha_t=\alpha_{min}\)

## 4.5 梯度裁剪（实现笔记）
- **直觉**：如果一次反传得到的整体梯度太大，就把“所有参数的梯度一起按同一个比例缩小”，避免一步走太猛导致训练不稳。
- **整体 L2 范数**：把所有参数的 `grad` 想成拼成一个大向量 \(g\)，则 \(\|g\|_2 = \sqrt{\sum_i \|g_i\|_2^2}\)（\(g_i\) 是每个参数张量的梯度）。
- **规则**（讲义给定 ε=1e-6）：若 \(\|g\|_2 > M\)，则对每个梯度原地做  
  \(g_i \leftarrow g_i \cdot \frac{M}{\|g\|_2 + \epsilon}\)；否则不变。  
  `requires_grad=False` 的参数没有 `grad`，直接跳过。

## 4.3 AdamW 训练资源核算（adamwAccounting）
> 口径：按讲义要求拆分“峰值内存”为 **参数 / 激活 / 梯度 / 优化器状态**。下面默认都用 float32（每个元素 4 bytes），并只按题目列出的激活项计数（忽略 softmax/SiLU/RMSNorm 的中间临时张量与其他开销）。

### (a) 峰值内存（代数式）
记：
- batch_size = \(B\)，context_length = \(S\)，num_layers = \(L\)
- d_model = \(d\)，num_heads = \(h\)，\(d_{ff}=4d\)
- vocab_size = \(V\)

**1) 参数（Parameters）**
- token embedding：\(Vd\)
- lm_head：\(Vd\)
- 每层：MHA \(4d^2\)（Q/K/V/O） + FFN \(3dd_{ff}\)（W1/W3/W2；若题目只算 W1/SiLU/W2，可把它当作 \(2dd_{ff}+dd_{ff}=3dd_{ff}\) 形式不变） + RMSNorm \(2d\)
- 最终 RMSNorm：\(d\)

总参数量：
\[
P = 2Vd + L(4d^2 + 3dd_{ff} + 2d) + d
\]
对应内存：\(\text{Mem}_{param}=4P\) bytes

**2) 梯度（Gradients）**
每个参数通常有同 dtype 的梯度：
\[
\text{Mem}_{grad}=4P\ \text{bytes}
\]

**3) AdamW 优化器状态（Optimizer state）**
AdamW 为每个参数元素存两份状态 \(m,v\)：
\[
\text{Mem}_{opt}=4\cdot (2P)\ \text{bytes}
\]
（`step` 等标量开销忽略）

**4) 激活（Activations）**（按题目列的“需要保存/用于反传”的项计数）
- 每层（一次前向）：
  - RMSNorm：2 次 → \(2\cdot(BSd)\)
  - MHA 子层：Q/K/V 投影 \(3(BSd)\)；\(QK^\top\) 和 softmax 概率各一份 \(2(BhS^2)\)；加权 V \(BSd\)；输出投影 \(BSd\)
  - FF 子层：W1 \(BSd_{ff}\)；SiLU 输出 \(BSd_{ff}\)；W2 输出 \(BSd\)

合并后每层激活元素数：
\[
A_{layer}(B)=B\big(8Sd + 2Sd_{ff} + 2hS^2\big)
\]

- 模型外（一次前向）：输出 embedding \(BSd\)；最终 RMSNorm \(BSd\)；logits \(BSV\)
\[
A_{outer}(B)=B(2Sd + SV)
\]

总激活元素数：
\[
A(B)=L\cdot A_{layer}(B) + A_{outer}(B)
\]
对应内存：\(\text{Mem}_{act}=4A(B)\) bytes

**峰值总内存（近似）**
\[
\text{Mem}_{peak}\approx \text{Mem}_{param}+\text{Mem}_{grad}+\text{Mem}_{opt}+\text{Mem}_{act}
=4\big(4P + A(B)\big)\ \text{bytes}
\]

### (b) 代入 GPT-2 XL，求 80GB 下最大 batch_size
GPT-2 XL：\(V=50257,S=1024,L=48,d=1600,h=25,d_{ff}=6400\)。

- **参数量**：\(P\approx 2{,}127{,}057{,}600\)
- **静态项（参数+梯度+AdamW 状态）**：
  \[
  4(1P + 1P + 2P)=16P \approx 34.033\ \text{GB}
  \]
  （这里按 \(1\text{GB}=10^9\) bytes）
- **激活项**（按上面 A(B) 计数）：
  \[
  \text{Mem}_{act} \approx 15.318\ \text{GB}\cdot B
  \]

因此总内存近似：
\[
\text{Mem}_{peak}(B)\approx 15.318\,B + 34.033\ \text{GB}
\]
在 80GB 显存约束下：
\[
15.318\,B + 34.033 \le 80 \Rightarrow B \lesssim 3.00
\]
所以最大整数 **batch_size = 3**。

### (c) 一步 AdamW 需要多少 FLOPs？（优化器更新本身）
AdamW 的更新是对每个参数元素做常数次逐元素运算（更新 m、v、开方/除法、更新参数、weight decay），因此：
- 若总参数元素数为 \(P\)，则优化器更新 FLOPs 量级为 **\(O(P)\)**。
- **代数式写法**：用上面 (a) 的参数量 \(P = 2Vd + L(4d^2 + 3dd_{ff} + 2d) + d\)，则
  \[
  \text{FLOPs}_{AdamW\_step}\approx c\cdot P
  = c\Big(2Vd + L(4d^2 + 3dd_{ff} + 2d) + d\Big)
  \]
  其中 \(c\) 是一个小常数（每个参数元素的逐元素运算次数；大约 \(10\sim 20\)）。
- **简要说明**：这部分是按参数元素数线性增长的逐元素计算；相比一次前向/反向的大矩阵乘 FLOPs，通常非常小（在 GPT-2 XL 场景下约为每步前后向 FLOPs 的 \(10^{-6}\) 量级）。

### (d) A100 单卡训练 GPT-2 XL 需要多少天？
已知：
- A100 理论 \(19.5\) TFLOP/s（float32），取 MFU=50% → 有效吞吐 \(\approx 9.75\times 10^{12}\) FLOP/s
- 训练 400K 步，batch=1024
- 前向 FLOPs（batch=1, S=context_length）见 3.6.3：记为 \(F_{fwd}\)
- 反向 FLOPs = 2×前向（Kaplan/Hoffmann 假设）

**每步总 FLOPs（主项）**
\[
F_{step}\approx (F_{fwd} + 2F_{fwd})\cdot B = 3BF_{fwd}
\]
（若把 (c) 的 AdamW 更新也算上：\(F_{step}\approx 3BF_{fwd} + cP\)，但通常可忽略。）

**代入 GPT-2 XL 数值**（3.6.3 算得 \(F_{fwd}\approx 4.513\times 10^{12}\) ，且 \(B=1024\)）：
\[
F_{step}\approx 3\times 1024\times 4.513\times 10^{12}\approx 1.386\times 10^{16}
\]
总 FLOPs：
\[
F_{total}\approx 4\times 10^5 \times 1.386\times 10^{16}\approx 5.546\times 10^{21}
\]
耗时（秒）：
\[
T\approx \frac{F_{total}}{9.75\times 10^{12}}\approx 5.69\times 10^{8}\ \text{s}
\]
换算成天：
\[
T\approx \frac{5.69\times 10^{8}}{86400}\approx 6.58\times 10^{3}\ \text{days}\approx 18\ \text{years}
\]
**结论**：按题设 float32 + 单卡 + MFU=50% 的假设，训练 GPT-2 XL 400K 步（batch=1024）需要约 **6584 天（约 18 年）**；这也解释了为什么实际需要多卡并行、混合精度、更小 batch/步数或更小模型。

## 5.1 数据加载（data_loading / get_batch）（实现笔记）
- **目标**：从一条长 token 序列 `dataset (N,)` 中随机切出语言模型训练样本：
  - `inputs (B,S) = dataset[start : start+S]`
  - `targets (B,S) = dataset[start+1 : start+S+1]`（永远右移 1）
- **起点范围**：为保证 `targets` 有长度 S，需要 `start ∈ [0, N-S-1]`，即可用起点个数是 `N - S`。
- **随机性**：每个 batch 中每条样本的 `start` 都应均匀随机采样（测试会检查分布）。
- **设备**：返回 `torch.long` 张量并放到指定 `device`（device 无效时应由 torch 抛错）。

## 5.2 Checkpoint（checkpointing）（实现笔记）
- **为什么用 state_dict**：`model.state_dict()`/`optimizer.state_dict()` 是 PyTorch 官方的“可序列化训练状态”，包含权重张量与优化器内部状态（如 AdamW 的 m/v、step）。
- **保存内容**：一个 dict 即可，最小需要三样：
  - `model_state`: `model.state_dict()`
  - `optimizer_state`: `optimizer.state_dict()`
  - `iteration`: 当前训练到的步数（int）
- **加载流程**：`payload = torch.load(...)` 后：
  - `model.load_state_dict(payload["model_state"])`
  - `optimizer.load_state_dict(payload["optimizer_state"])`
  - 返回 `payload["iteration"]`

## 5.3 训练脚本（training_together）（实现笔记）
- **最小训练循环**：每步做 `get_batch` → `logits=model(x)` → `loss=cross_entropy(logits.reshape(BS,V), y.reshape(BS))` → `loss.backward()` →（可选）梯度裁剪 → `optimizer.step()`，并打印 loss。
- **学习率调度**：每步用 `get_lr_cosine_schedule(it, ...)` 得到 `lr_t`，写回 `optimizer.param_groups[0]["lr"]`。
- **注意初始化**：真实训练需要合理参数初始化；测试通常会覆盖权重，所以初始化 bug 在测试里可能不显现，但训练会直接 NaN。

## 6 解码/生成（decoding）（实现笔记）
- **自回归生成**：给定 prompt token 序列，循环：
  - 前向得到 `logits (B, seq, V)`，取最后位置 `logits[:, -1, :]`
  - 采样得到 `next_id`，拼到序列末尾，直到生成 `<|endoftext|>`（eos）或达到 `max_new_tokens`
- **温度（temperature）**：对 logits 做缩放 `logits / temperature` 再 softmax。`temperature=0` 退化为贪心（argmax）。
- **top-p（nucleus）**：把概率从大到小排序，取最小集合使累计概率 ≥ p，只在该集合内重新归一化并采样。

## 7.1 实验记录（experiment_log）（实现笔记）
- **要记录什么**：至少能画两条曲线：
  - `loss vs step`（收敛情况）
  - `loss vs wall_time`（吞吐/效率）
- **我们做的最小实现**：
  - `cs336_basics/experiment_log.py::ExperimentLogger`：每一步写一行 JSONL（dict）到文件
  - `cs336_basics/train.py` 增加 `--log_path`/`--run_name`，每步记录：`step/lr/loss/wall_time_sec`
  - 可选启用 wandb（默认建议 `offline`）：`--wandb --wandb_mode offline --wandb_project ...`
- **怎么画曲线（思路）**：把 jsonl 读成表格（pandas 或简单脚本），按 `step` 作图即可；对比不同 run_name（不同 lr/batch）就是你的实验日志。
- **Senior 风格落盘习惯（推荐）**：每次实验自动新建一个目录（含时间戳 + 关键信息），把 `stdout/metrics/ckpt/summary/generations` 全放在该目录里，并用 `runs/latest_*` 软链指向最新一次，避免 `runs/` 越堆越乱。

## 7.2 TinyStories 实验（运行模板）
- **已准备的数据（示例路径）**：
  - tokenizer：`data/tokenizer/ts_vocab.json` + `data/tokenizer/ts_merges.txt`（可用子集训练得到）
  - token ids：`data/tokens/ts_train.bin`（int32, 1D）+ `data/tokens/ts_valid.bin`
- **第一次 GPU 短跑 smoke（先确认能收敛+能写日志）**：
  - 建议先跑 500~2000 步，`eval_every` 设小一点（比如 100~200），确认 `val_loss` 随步数下降。
  - 参考命令（按讲义的 TinyStories baseline 结构）：
    - `vocab_size=10000, context_length=256, d_model=512, d_ff=1344, num_layers=4, num_heads=16, rope_theta=10000`
- **8 卡怎么用**：当前训练脚本是单卡（`--device cuda:0`），但你可以用 8 张卡并行跑 8 个不同超参组合（lr/batch），每个进程绑定一张卡（例如用 `CUDA_VISIBLE_DEVICES=0`/`1`/...）。

### 7.2 记录：学习率扫描（bs=64, steps=1000）
- **第一轮（max_lr: 2e-4/3e-4/4e-4/5e-4/6e-4/8e-4）**：val_loss 随 lr 增大持续下降，当前最好 `8e-4`（min val_loss ≈ **1.0987**）。
- **第二轮（max_lr: 8e-4/1e-3/1.2e-3/1.5e-3/2e-3/3e-3）**：仍全部稳定（无 NaN），最优变为 `2e-3`（min val_loss ≈ **1.0225**），`3e-3` 略差（≈ **1.0284**）。
- **下一步建议**：继续把 max_lr 往上推到出现发散/不稳（满足 7.2(b) 的“发散曲线”），同时用当前最佳 lr（2e-3）跑更长步数以提升最终验证损失（7.2(a)）。

### 7.2 下一步：长跑（对齐讲义 token 预算）
- 采用当前最佳 `max_lr=2e-3`，设置 `batch=64, context=256, steps=20000`，处理 tokens 数为 \(64\times 256\times 20000 = 327{,}680{,}000\)（与讲义示例一致量级）。
- 定期 `eval_every=1000` 记录 `val_loss`，`save_every=5000` 保存 checkpoint，确保后续可用于 7.4 生成文本。

### 7.2 记录：长跑结果（bs=64, steps=20000）
- 最终：`val_loss≈0.7279`（step=19999），`train_loss≈0.6924`
- 最好：`min val_loss≈0.7244`（step=16999）
- checkpoint：`runs/ts_longrun_ckpt.pt`（iteration=20000）

### 7.3 记录：batch size 探测（A800 40GB, ctx=256, AMP=bf16）
目的：在单卡上找“**稳定 + 吞吐高**”的 batch（我们是多卡并行跑多个单卡实验，不是 DDP）。

探测脚本产出的短日志：`runs/batch_probe_bs*.tsv`（只在 eval 步写一行）。

- **bs=192**：max_mem≈**19.2GB**，tokens/s≈**145k**（it=299 时）
- **bs=256**：max_mem≈**25.5GB**，tokens/s≈**153k**
- **bs=320**：max_mem≈**31.8GB**，tokens/s≈**156k**
- **bs=384**：max_mem≈**38.1GB**，tokens/s≈**156.6k**（已经接近 40GB 上限，容易被碎片/别的进程顶爆）
- **bs=448**：**OOM**（batch 太大时，\(BS\times V\) 的 logits/loss 相关中间量会成为显存瓶颈）

结论（本机 A800 40GB）：**建议默认用 bs=320**（吞吐接近 bs=384，但显存更有余量）；追求极限可尝试 bs=384，但要接受更容易 OOM。

### （可选）Token 等价对比实验：bs=64 vs bs=320
为公平比较“速度/效率”，保持处理的总 tokens 相同：
- 原 longrun：\(64\times 20000\times 256 = 327{,}680{,}000\)
- 若用 `bs=320`、`ctx=256`，则所需步数：
  \[
  steps = 327{,}680{,}000 / (320\times 256) = 4000
  \]
- 脚本：`scripts/run_longrun_token_equiv_bs320.sh`（输出进带时间戳的 run 目录）

## 7.4 生成（samples）
- 使用最终 checkpoint：`runs/ts_longrun_ckpt.pt`
- 生成脚本：`scripts/run_generate_longrun.sh`（内部调用 `python -m cs336_basics.generate`）
- 默认采样参数：`prompt="Once upon a time"`, `max_new_tokens=400`, `temperature=0.8`, `top_p=0.95`, `num_samples=3`
- 输出文件：`runs/ts_longrun_generations.txt`（把生成结果粘贴几段到作业里并点评：连贯性、重复、是否像童话/故事、是否会跑偏/胡言乱语等）
- 观察（本次生成的典型现象）：
  - 会出现 `"<|endoftext|>"`：这是训练语料中样本边界 token；若不设置 eos 停止，模型会继续生成并“开始新故事”。
  - 解决：生成时把 `<|endoftext|>` 作为 eos（遇到就停），避免一段输出里混入多段故事。



