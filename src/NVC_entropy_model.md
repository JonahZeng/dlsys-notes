# 深入理解编解码神经网络

## 损失函数
一般来说，我们对编解码的评价标准是：**码流越小越好，失真度越低越好**。
$$
Loss = MSE + \lambda * BitRate
$$
`MSE`就是原始图像和解码后图像的像素值差异，非常好计算，并且是可微的。问题在于如何计算`BitRate`？如果按照传统方式做一次`AE（算术编码）+AD（算术解码）`来统计，结果可得，但是它**不可导**，无法用于训练。

## 使用交叉熵估计码流损失
根据香农信息论，概率为 \\(P_0\\) 的符号在理想算术编码下占用的比特数为 \\(-\log_2 P_0\\)，如果我们给某个集合预测的概率分布是\\(P_0\\)，但它的实际分布是\\(P_1\\)，那么总预估的`Rate Loss`就是：
$$
\text{Rate Loss} = H(P_1, P_0) = -\sum_{k} P_1(k) \log_2 P_0(k)
$$
这里有一个简化计算，可以在计算损失的时候不去统计实际的`P1`：
- 设总共有 \\(N\\) 个元素，其中取值等于 \\(k\\) 的元素出现了 \\(n_k\\) 次（即 \\(P_1(k) = \frac{n_k}{N}\\)）。
- 把所有 \\(N\\) 个元素的 \\(-\log_2 P_0(\tilde{y}_i)\\) 加起来求平均：

$$
\begin{aligned}
\frac{1}{N} \sum\_{i=1}^{N} -\log_2 P_0(\tilde{y}\_i)
&= \frac{1}{N} \sum\_{k} n_k \left(-\log_2 P_0(k)\right) \\\\
&= -\sum\_{k} \frac{n_k}{N} \log_2 P_0(k) \\\\
&= -\sum\_{k} P_1(k) \log_2 P_0(k)
\end{aligned}
$$
所以这里我们可以推出，在计算`Bit Rate Loss`的时候，只要遍历所有的值，并找到它的预测概率，然后取对数取，负数即可。

拆解公式也可以看出，其实就是把`Bit Rate Loss`概括为理论上的最小码流加上概率预测偏差导致的KL散度损失。
$$
H(P_1, P_0) = \underbrace{-\sum\_{k} P_1(k) \log_2 P_1(k)}\_{\text{真实信息熵 } H(P_1)\text{（理论压缩极限）}} + \underbrace{\sum\_{k} P_1(k) \log_2 \frac{P_1(k)}{P_0(k)}}\_{\text{KL 散度 } D\_{\text{KL}}(P_1 \\, \Vert \\, P_0)\text{（额外浪费的比特）}}
$$

## 如何准确预测概率
这里给定一个具体的例子：

![hyperprior_enc](./assets/hyperprior_enc.png)

通过下采样给超先验数据做编码，如何预测中间结果经过`Q`量化后的值分布概率？
答案是，预测当前tensor channel的分布概率是由一个小模型负责，它的输出保持单调递增，在最后阶段经过`sigmod`保证输出在[0, 1]范围内，输出CDF（累计概率分布函数），并且这个模型是和编解码任务一起训练的，如果它预测不准确，会导致`Bit Rate Loss`增大：
```python
class Bitparm(nn.Module):
    def __init__(self, qp_num, channel, final=False):
        super().__init__()
        self.final = final
        self.h = nn.Parameter(torch.nn.init.normal_(
            torch.empty([qp_num, channel, 1, 1]), 0, 0.01))
        self.b = nn.Parameter(torch.nn.init.normal_(
            torch.empty([qp_num, channel, 1, 1]), 0, 0.01))
        if not final:
            self.a = nn.Parameter(torch.nn.init.normal_(
                torch.empty([qp_num, channel, 1, 1]), 0, 0.01))
        else:
            self.a = None

    def forward(self, x, index):
        h = torch.index_select(self.h, 0, index)
        b = torch.index_select(self.b, 0, index)
        x = x * F.softplus(h) + b
        if self.final:
            return x

        a = torch.index_select(self.a, 0, index)
        return x + torch.tanh(x) * torch.tanh(a)

class BitEstimator(AEHelper, nn.Module):
    def __init__(self, qp_num, channel):
        super().__init__()
        self.f1 = Bitparm(qp_num, channel)
        self.f2 = Bitparm(qp_num, channel)
        self.f3 = Bitparm(qp_num, channel)
        self.f4 = Bitparm(qp_num, channel, True)
        self.qp_num = qp_num
        self.channel = channel

    def forward(self, x, index):
        return self.get_cdf(x, index)

    def get_logits_cdf(self, x, index):
        x = self.f1(x, index)
        x = self.f2(x, index)
        x = self.f3(x, index)
        x = self.f4(x, index)
        return x

    def get_cdf(self, x, index):
        return torch.sigmoid(self.get_logits_cdf(x, index))

    def get_prob(self, x, index):
        dtype = x.dtype
        x = x.float()
        lower = torch.sigmoid(self.get_logits_cdf(x - 0.5, index))
        upper = torch.sigmoid(self.get_logits_cdf(x + 0.5, index))
        prob = upper - lower
        return prob.to(dtype)
```

### 1. 整体定位与数据流（Factorized Entropy Model）

结合上图，`Hyper Enc` 将主干特征下采样为超先验 `z`（例如 `(B, 128, 34, 30)`），再经过量化 `Q` 得到离散张量 `z_hat`。由于 `z_hat` 已经是整条链路最顶层的超先验，**没有更上层的网络为它预测均值和方差**，因此 `BitEstimator` 采用**通道独立、空间共享**的 1D 因子分解熵模型（Factorized Entropy Model）来拟合每个通道的边缘概率分布。

- **多码率参数设计（QP 支持）**：`Bitparm` 中的参数形状为 `[qp_num, channel, 1, 1]`。前向时通过 `torch.index_select(..., 0, index)` 按当前样本的 QP 索引取出对应参数切片 `[B_or_1, channel, 1, 1]`，随后沿空间维度 `(H, W)` 自动广播，不同通道之间、不同空间位置之间互不混合。
- **极轻量的参数规模**：`BitEstimator` 仅由 4 层 `Bitparm` 串联组成。`f1`～`f3` 每层含 `h, b, a` 3 个标量参数，末层 `f4`（`final=True`）含 `h, b` 2 个标量参数，即每个 `(qp, channel)` 组合总共只有 **11 个可学习参数**（当 `channel=128` 时，单个 QP 仅 1408 个参数）。

```mermaid
flowchart TD
    X["输入 z_hat: (B, C, H, W)"] --> F1["f1: Bitparm (线性 + tanh残差)"]
    IDX["QP 索引 index"] -.->|"index_select 选取 QP 参数"| F1
    IDX -.-> F2
    IDX -.-> F3
    IDX -.-> F4
    F1 --> F2["f2: Bitparm (线性 + tanh残差)"]
    F2 --> F3["f3: Bitparm (线性 + tanh残差)"]
    F3 --> F4["f4: Bitparm (final=True, 仅线性层)"]
    F4 --> SIG["sigmoid -> CDF(x) in (0, 1)"]
    SIG --> PROB["get_prob: CDF(x + 0.5) - CDF(x - 0.5)"]
```

### 2. 核心单元 `Bitparm`：如何严格保证单调递增

任意合法的累计分布函数（CDF）必须满足**单调非减**且值域落在 `(0, 1)`。`Bitparm` 在结构上对每个通道独立执行以下两步单调变换：

1. **正斜率仿射变换**：
   $$
   u = \text{softplus}(h) \cdot x + b
   $$
   其中 \\(\text{softplus}(h) = \ln(1 + e^h) > 0\\)，保证缩放系数恒为正，避免梯度训练过程中斜率翻转破坏单调性。

2. **单调非线性残差（仅 `final=False` 的 `f1`～`f3` 执行）**：
   $$
   g(u) = u + \tanh(a) \cdot \tanh(u)
   $$
   对 \\(u\\) 求导可得：
   $$
   g'(u) = 1 + \tanh(a) \cdot \left(1 - \tanh^2(u)\right)
   $$
   因为 \\(\tanh(a) \in (-1, 1)\\) 且 \\(1 - \tanh^2(u) \in (0, 1]\\)，两者乘积恒严格大于 \\(-1\\)，所以 \\(g'(u) > 0\\) 恒成立。这组残差非线性既能让网络拟合非高斯、重尾或多峰等任意复杂的 1D 分布，又从数学上锁定了严格递增性质。

3. **复合映射与归一化**：四个严格单调递增的 `Bitparm` 层依次复合（`f1 -> f2 -> f3 -> f4`），最后经同样严格单调递增的 `sigmoid` 映射到 \\((0, 1)\\)，即得到满足 \\((-\infty, +\infty) \to (0, 1)\\) 的合法连续 CDF。

### 3. 从连续 CDF 到离散概率：`get_prob`

量化操作 `Q`（四舍五入取整）会把连续区间 \\([x - 0.5, x + 0.5]\\) 内的所有值映射到同一个整数符号 \\(x\\)（即 `z_hat` 中的离散值），因此该符号的离散概率质量等于区间两端的 CDF 差值：

$$
P(x) = \text{CDF}(x + 0.5) - \text{CDF}(x - 0.5)
$$

代码实现中 `get_prob` 会先将输入 `x = x.float()` 转为 FP32 计算 `upper - lower`，再转回原 `dtype`。这是因为在 FP16/BF16 半精度训练或推理下，分布尾部接近 `0` 或 `1` 的区域极易发生精度丢失，导致 `upper - lower` 下溢为 `0`，进而在计算交叉熵 \\(-\log_2 P\\) 时产生 `Inf`/`NaN`。

### 4. 训练与推理阶段的衔接

- **训练阶段**：将量化（或训练时常用的加均匀噪声近似）后的 `z_hat` 输入 `get_prob`，直接得到每个元素的预测概率 \\(P_0(\hat{z}\_i)\\)，代入前文交叉熵公式 \\(-\sum\_{i} \log_2 P_0(\hat{z}\_i)\\) 得到 `Bit Rate Loss`。由于整条链路完全可微，反向传播会同时更新 `Hyper Enc` 的特征提取权重与 `BitEstimator` 的分布参数（`h, b, a`），使两者共同对齐实际特征分布。
- **推理阶段**：`BitEstimator` 继承自 `AEHelper`。在部署前，只需对离散整数取值范围内的所有候选值调用 `get_cdf`，即可为每个 QP、每个通道离线生成固定的 **CDF 查找表**；编码端将该表交给算术编码器（对应图中的 `BitEnc`）把 `z_hat` 无损压缩写入码流，解码端则使用完全一致的 CDF 表执行算术解码无损恢复 `z_hat`。

## 算术编码

在训练阶段，我们通过 `BitEstimator.get_prob` 计算连续的浮点概率来求导优化；而在实际推理编解码时，需要把 `BitEstimator` 为每个 `(qp, channel)` 预测出的连续 CDF 曲线**固化为离散整数查找表**，再交由算术编码器（`BitEnc`）和算术解码器（`BitDec`）对量化后的整数张量 `z_hat` 进行无损压缩与还原。

```mermaid
flowchart LR
    subgraph Offline["初始化阶段（仅执行一次）"]
        M["BitEstimator.get_cdf"] --> Q["尾部截断 + 定点量化到 [0, M]"]
        Q --> TBL["整数 CDF 查找表 cdf_table & 偏移 offset (per QP, channel)"]
    end

    subgraph Encode["编码端 (BitEnc)"]
        Z["z_hat: (1, C, H, W)"] --> MAP["符号映射 s = z_hat - offset"]
        TBL --> ENC["查表 + 算术编码 (Range / rANS) + 越界 Bypass"]
        MAP --> ENC
        ENC --> BS["二进制码流 bitstream"]
    end

    subgraph Decode["解码端 (BitDec)"]
        BS --> DEC["二分查表还原 s + 越界 Bypass 解码"]
        TBL --> DEC
        DEC --> REC["z_hat = s + offset -> Hyper Dec"]
    end
```

### 1. 离线构建整数 CDF 查找表（从连续曲线到定点数表）

算术编码要求**编码端和解码端对任意符号使用的区间划分完全比特一致**。如果直接使用浮点数 CDF，哪怕 1 ULP 的舍入误差都会导致后续解码状态彻底错位，因此工程上必须把连续 CDF 量化到整数区间 `[0, M]`（通常取精度 \\(M = 2^{16} = 65536\\)）：

1. **按 `(qp, channel)` 确定有效符号范围（尾部截断）**：
   虽然 `z_hat` 在理论上可以取任意整数，但绝大部分概率质量集中在均值为 0 附近的有限区间内。工程上会设定一个极小的尾部阈值（如 `tail_mass = 1e-9`），通过求解 `CDF(x) = tail_mass / 2` 与 `CDF(x) = 1 - tail_mass / 2` 找到左右边界整数 `min_c` 和 `max_c`，令偏移量 `offset = min_c`，表长为 `L = max_c - min_c + 2`（末尾额外预留 1 个**越界/逃逸符号**）。
2. **半整数采样与严格单调约束**：
   将整数取值 `k` 映射为非负查表下标 `s = k - offset`，在半整数点 `k - 0.5` 与 `k + 0.5` 处调用 `BitEstimator.get_cdf`，乘以 `M` 后取整得到整数数组 `cdf_table`（长度为 `L + 1`）：
   - 强制固定首尾端点：`cdf_table[0] = 0`，`cdf_table[L] = M`；
   - 保证每个符号至少分配到 1 个刻度（避免出现概率为 0 导致无法编码的死锁）：`cdf_table[s + 1] - cdf_table[s] >= 1`。
3. **推理零神经网络开销**：
   由于 `BitEstimator` 是无条件（Factorized）熵模型，各 `(qp, channel)` 的 CDF 仅依赖模型静态权重，与输入图像内容无关。因此 `cdf_table` 和 `offset` 只需在**模型加载初始化时生成一次**，逐帧编码 `z_hat` 时完全不需要再运行 `BitEstimator`。

### 2. 符号映射与越界处理（Bypass / Escape 机制）

给定待编码张量 `z_hat`（形状为 `(1, C, H, W)`，如 `(1, 128, 34, 30)`）以及当前帧的 `qp_index`，编码器按固定遍历顺序（例如逐通道 `c`，再按空间位置 `h, w` 顺序遍历）逐元素编码：

- 计算表内符号下标：`s = int(z_hat[c, h, w]) - offset[qp, c]`。
- **常规范围（`0 <= s < L - 1`）**：直接用 `cdf_table[qp, c]` 查出区间 `[cdf[s], cdf[s + 1])` 送入算术编码器。
- **越界情况（`s < 0` 或 `s >= L - 1`）**：先用 `cdf_table[qp, c]` 编码末尾预留的**逃逸符号（Escape Symbol）** `s_esc = L - 1`，紧接着使用等概率的 **Bypass 模式**（如指数哥伦布编码 Exp-Golomb 或定长比特）直接写出原始差值，从而对极端离群值依然保持 100% 无损可逆。

### 3. 算术编码核心：区间细分与码长等价性

算术编码把整个待编码序列映射到 `[0, 1)` 内的一个子区间 `[low, high)`。初始区间为 `[0, 1)`，每读入一个符号 `s`，就按当前通道的归一化累计概率 \\(F\_c(s) = \text{cdf}[s] / M\\) 缩小区间：

$$
\begin{aligned}
\text{range} &= \text{high} - \text{low} \\\\
\text{high}^\prime &= \text{low} + \text{range} \cdot F\_c(s + 1) \\\\
\text{low}^\prime &= \text{low} + \text{range} \cdot F\_c(s)
\end{aligned}
$$

新区间宽度恰好等于原宽度乘以该符号的预测概率 \\(P(s) = F\_c(s + 1) - F\_c(s)\\)。编码完所有 \\(N\\) 个元素后，最终区间宽度为 \\(W = \prod\_{i=1}^{N} P(s\_i)\\)。在二进制下唯一标识一个宽度为 \\(W\\) 的区间所需的比特数约为：

$$
-\log_2 W = -\log_2 \left(\prod\_{i=1}^{N} P(s\_i)\right) = \sum\_{i=1}^{N} -\log_2 P(s\_i)
$$

这正是前文训练阶段使用的交叉熵 `Bit Rate Loss`——**模型预测的概率分布 \\(P_0\\) 越接近真实分布 \\(P_1\\)，算术编码输出的真实比特流就越短**。

工程实现中为了避免无限高精度小数运算，通常采用以下两种定点整数方案之一：
- **Range Coder（区间编码 + 重归一化）**：用定点数整数维护 `[low, high)`。每当 `low` 和 `high` 的最高位字节（或比特）相同时，立刻把该确定位输出到码流缓冲区，并将区间左移放大（Renormalization），防止整数下溢。
- **rANS（Range Asymmetric Numeral Systems，DCVC / CompressAI 常用实现）**：不再维护上下界两个端点，而是只维护单个整数状态 `state`，以栈式（后进先出 LIFO）方式编码符号 `s`：
  $$
  \text{state}^\prime = \left\lfloor \frac{\text{state}}{f\_s} \right\rfloor \cdot M + \text{cdf}[s] + (\text{state} \bmod f\_s)
  $$
  其中 \\(f\_s = \text{cdf}[s + 1] - \text{cdf}[s]\\) 为整数频数；当 `state` 超过上限时将其低位字节刷出到码流缓冲。rANS 压缩率与传统算术编码一致，但没有进位传播问题，更利于 CPU/GPU 向量化并行。

### 4. 极简手算示例

假设某个通道的整数取值仅在 `{-1, 0, 1}` 之间，对应的预测概率为 `[0.2, 0.6, 0.2]`，则 CDF 表为 `[0.0, 0.2, 0.8, 1.0]`（下标 `0, 1, 2` 分别对应 `-1, 0, 1`）。现在对序列 `[0, -1]` 进行编码：

1. **初始区间**：`[0.0, 1.0)`，宽度为 `1.0`。
2. **编码第一个符号 `0`（下标 `1`，CDF 区间 `[0.2, 0.8)`）**：
   - `low = 0.0 + 1.0 * 0.2 = 0.2`
   - `high = 0.0 + 1.0 * 0.8 = 0.8`
   - 区间更新为 `[0.2, 0.8)`，宽度 `0.6`。
3. **编码第二个符号 `-1`（下标 `0`，CDF 区间 `[0.0, 0.2)`）**：
   - `low = 0.2 + 0.6 * 0.0 = 0.20`
   - `high = 0.2 + 0.6 * 0.2 = 0.32`
   - 区间更新为 `[0.20, 0.32)`，宽度 `0.12`（理论信息量 \\(-\log_2 0.12 \approx 3.06\text{ bits}\\)）。
4. **输出码流**：在 `[0.20, 0.32)` 内选取二进制表示最短的小数，例如 `0.25`，二进制为 \\(0.25 = (0.01)\_2\\)，实际只需发出比特串 `01` 即可唯一落入该区间；解码端看到 `0.25` 落在 `[0.2, 0.8)` 内即可还原第一个符号为 `0`，将区间缩放到 `[0.2, 0.8)` 后再看 `0.25` 落在其子区间 `[0.20, 0.32)` 内即可还原第二个符号为 `-1`。

### 5. 解码端还原 `z_hat` 的逆过程

解码端收到码流后执行与编码端完全对称的逆操作：

1. **读取头信息**：解析出当前帧的 `qp_index` 与 `z_hat` 尺寸 `(C, H, W)`，据此索引到与编码端完全相同的静态 `cdf_table[qp_index]` 和 `offset[qp_index]`。
2. **按相同遍历顺序解码**（若使用 rANS，由于其栈式特性，解码出的序列顺序与编码写入顺序相反，编码端逆序压入即可使解码端顺序读出）：
   - 将当前码流状态映射为 `[0, M)` 内的整数值 `val`；
   - 在 `cdf_table[qp, c]` 中**二分查找**满足 `cdf[s] <= val < cdf[s + 1]` 的唯一符号下标 `s`；
   - 若 `s == L - 1`（逃逸符号），则紧接着从码流中用 Bypass 模式读回原始越界值；否则直接还原整数值 `z_hat[c, h, w] = s + offset[qp, c]`；
   - 根据 `cdf[s]` 与 `cdf[s + 1]` 更新解码器状态，并从码流补充消耗掉的比特。
3. **送入超先验解码器**：所有 `(C, H, W)` 元素还原完毕后，重整回 `(1, C, H, W)` 的 `z_hat` 送入 `Hyper Dec`，恢复出主特征所需的熵参数（如均值 `mu` 与尺度 `sigma`）。
