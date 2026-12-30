# yolov5s 结构分析
这里特指coco数据集，输入是640x640

## backbone

本节基于 **YOLOv5s（v6.0 / v7.0 架构）**，主干网络采用 **CSPDarknet + SPPF** 结构，输入张量为 `[bs, 3, 640, 640]`。

在 `yolov5s.yaml` 中，模型通过两个缩放系数对基础结构进行裁剪：
- **`depth_multiple = 0.33`**：控制 `C3` 模块内 `Bottleneck` 的重复次数，实际重复数为 `max(round(n * 0.33), 1)`。
  - 例如配置中 `n = 3, 6, 9, 3`，缩放后分别为 `1, 2, 3, 1`。
- **`width_multiple = 0.50`**：控制每层输出通道数，通道数整体减半（如 `64 -> 32`、`1024 -> 512`）。

Backbone 共执行 5 次步长为 2 的下采样（总步长 `stride = 32`），并引出 3 个不同尺度的特征图送往 Neck：
- **P3（Layer 4，`stride = 8`）**：`[bs, 128, 80, 80]`
- **P4（Layer 6，`stride = 16`）**：`[bs, 256, 40, 40]`
- **P5（Layer 9，`stride = 32`）**：`[bs, 512, 20, 20]`

### 核心基础模块

#### 1. `Conv`（CBS：Conv2d + BatchNorm2d + SiLU）

YOLOv5 的基本卷积单元由无偏置卷积、批归一化和 SiLU 激活函数组成。值得注意的是，**Layer 0** 使用 `k=6, s=2, p=2` 的大卷积核直接将 `640×640` 下采样至 `320×320`，替代了早期 v5.0 中的 `Focus` 切片拼接层——两者在理论感受野上等价，但 `6×6` 卷积在 GPU / NPU 上的部署与推理效率更高。

```python
class Conv(nn.Module):
    # Standard convolution: Conv2d -> BatchNorm2d -> SiLU
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p), groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU() if act is True else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))
```

#### 2. `Bottleneck` 与 `C3`（CSP Bottleneck with 3 Convs）

`C3` 源自 CSPNet 思想，由 3 个 `1×1 Conv` 和若干串联的 `Bottleneck` 组成：
- 输入 `x` 分别经过 `cv1`（主分支）和 `cv2`（直连分支 / CSP bypass），通道数均压缩为 `c_ = int(c2 * 0.5)`；
- 主分支通过 `n` 个 `Bottleneck`（其中 `e=1.0`，内部隐藏通道仍为 `c_`），直连分支保持原特征直接绕过；
- 两分支在通道维 `Concat` 拼接回 `2 * c_` 通道，最后经过 `cv3`（`1×1 Conv`）融合输出 `c2` 通道。
- **Backbone 中的 `C3` 默认 `shortcut=True`**，即在 `Bottleneck` 中保留残差连接，有利于深层网络梯度传播；而 Neck 中的 `C3` 则设为 `shortcut=False`。

```python
class Bottleneck(nn.Module):
    # Standard bottleneck
    def __init__(self, c1, c2, shortcut=True, g=1, e=0.5):
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_, c2, 3, 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class C3(nn.Module):
    # CSP Bottleneck with 3 convolutions
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)  # 主分支降维
        self.cv2 = Conv(c1, c_, 1, 1)  # 直连分支降维
        self.cv3 = Conv(2 * c_, c2, 1) # 拼接后融合
        self.m = nn.Sequential(
            *(Bottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n))
        )

    def forward(self, x):
        # [bs, c_, H, W] cat [bs, c_, H, W] -> [bs, 2*c_, H, W] -> [bs, c2, H, W]
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))
```

#### 3. `SPPF`（Spatial Pyramid Pooling - Fast）

`SPPF` 位于 Backbone 末端（Layer 9），先将输入通道减半（`512 -> 256`），再**串联** 3 次 `MaxPool2d(k=5, s=1, p=2)`：
- `y1 = m(x)` 等效于 `5×5` 最大池化；
- `y2 = m(y1)` 连续两次 `5×5` 池化，等效于 `9×9` 感受野；
- `y3 = m(y2)` 连续三次 `5×5` 池化，等效于 `13×13` 感受野。

随后将 `[x, y1, y2, y3]` 沿通道维拼接为 `256 * 4 = 1024` 通道，再经 `1×1 Conv` 映射回 `512` 通道。它在 `20×20` 特征图上融合了多尺度全局上下文信息，且计算量比旧版并行 `SPP`（同时跑 `5×5 / 9×9 / 13×13`）更小，速度约快 2 倍。

```python
class SPPF(nn.Module):
    # Spatial Pyramid Pooling - Fast (equivalent to SPP(k=(5, 9, 13)))
    def __init__(self, c1, c2, k=5):
        super().__init__()
        c_ = c1 // 2  # 512 -> 256
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * 4, c2, 1, 1)  # 1024 -> 512
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x):
        x = self.cv1(x)
        y1 = self.m(x)   # 等效 5x5 感受野
        y2 = self.m(y1)  # 等效 9x9 感受野
        y3 = self.m(y2)  # 等效 13x13 感受野
        return self.cv2(torch.cat((x, y1, y2, y3), 1))
```

### Backbone 结构流图

```mermaid
flowchart TD
    IN["Input: (bs, 3, 640, 640)"] --> L0["L0: Conv(3->32, k=6, s=2, p=2) | (bs, 32, 320, 320)"]
    L0 --> L1["L1: Conv(32->64, k=3, s=2, p=1) | (bs, 64, 160, 160)"]
    L1 --> L2["L2: C3(64->64, n=1, shortcut=True) | (bs, 64, 160, 160)"]
    L2 --> L3["L3: Conv(64->128, k=3, s=2, p=1) | (bs, 128, 80, 80)"]
    L3 --> L4["L4: C3(128->128, n=2, shortcut=True) | (bs, 128, 80, 80)"]
    L4 --> L5["L5: Conv(128->256, k=3, s=2, p=1) | (bs, 256, 40, 40)"]
    L5 --> L6["L6: C3(256->256, n=3, shortcut=True) | (bs, 256, 40, 40)"]
    L6 --> L7["L7: Conv(256->512, k=3, s=2, p=1) | (bs, 512, 20, 20)"]
    L7 --> L8["L8: C3(512->512, n=1, shortcut=True) | (bs, 512, 20, 20)"]
    L8 --> L9["L9: SPPF(512->512, k=5) | (bs, 512, 20, 20)"]

    L4 -.->|"P3 (stride=8)"| NP3["送入 Neck L16"]
    L6 -.->|"P4 (stride=16)"| NP4["送入 Neck L12"]
    L9 -.->|"P5 (stride=32)"| NP5["送入 Neck L10"]
```

### Backbone 逐层维度表（Layer 0 ~ Layer 9）

| Layer | 来源 | 模块与参数（YOLOv5s 缩放后） | 输出维度 | 步长 / 备注 |
| :---: | :---: | :--- | :--- | :--- |
| L0 | Input | `Conv(3, 32, k=6, s=2, p=2)` | `[bs, 32, 320, 320]` | stride 2（P1，替代旧版 Focus） |
| L1 | L0 | `Conv(32, 64, k=3, s=2, p=1)` | `[bs, 64, 160, 160]` | stride 4（P2） |
| L2 | L1 | `C3(64, 64, n=1, shortcut=True)` | `[bs, 64, 160, 160]` | `depth: round(3*0.33)=1` |
| L3 | L2 | `Conv(64, 128, k=3, s=2, p=1)` | `[bs, 128, 80, 80]` | stride 8（P3） |
| L4 | L3 | `C3(128, 128, n=2, shortcut=True)` | `[bs, 128, 80, 80]` | **→ Neck P3（L16 拼接）**，`round(6*0.33)=2` |
| L5 | L4 | `Conv(128, 256, k=3, s=2, p=1)` | `[bs, 256, 40, 40]` | stride 16（P4） |
| L6 | L5 | `C3(256, 256, n=3, shortcut=True)` | `[bs, 256, 40, 40]` | **→ Neck P4（L12 拼接）**，`round(9*0.33)=3` |
| L7 | L6 | `Conv(256, 512, k=3, s=2, p=1)` | `[bs, 512, 20, 20]` | stride 32（P5） |
| L8 | L7 | `C3(512, 512, n=1, shortcut=True)` | `[bs, 512, 20, 20]` | `round(3*0.33)=1` |
| L9 | L8 | `SPPF(512, 512, k=5)` | `[bs, 512, 20, 20]` | **→ Neck P5（L10 输入）**，多尺度上下文融合 |

## neck

YOLOv5 的 Neck 采用 **FPN（Feature Pyramid Network）+ PAN（Path Aggregation Network）** 双向特征金字塔结构，用于解决单一尺度特征的固有矛盾：
- **浅层特征（如 P3，`80×80`）**：空间分辨率高、位置细节准确，但语义信息较弱；
- **深层特征（如 P5，`20×20`）**：语义信息强、感受野大，但空间定位较为粗糙。

Neck 通过两条路径完成多尺度特征双向融合：
1. **自顶向下 FPN（Layer 10 ~ 17）**：从 P5 出发，依次经过 `1×1 Conv` 降维和 `2×` 最近邻上采样（`Upsample(scale_factor=2, mode='nearest')`），与 Backbone 的 P4（L6）、P3（L4）进行通道拼接，把高层**强语义信息**传递给低层特征图；L17 输出最终的 **P3**（小目标）。
2. **自底向上 PAN（Layer 18 ~ 23）**：从 L17（P3）出发，依次经过 `3×3, s=2 Conv` 下采样，与 FPN 阶段的中间节点（L14、L10）进行通道拼接，把底层**精准定位信息**回传到中高层特征图；L20 输出 **P4**（中目标），L23 输出 **P5**（大目标）。

设计细节要点：
- 与传统 FPN 使用逐元素相加（`Add`）不同，YOLOv5 全程使用通道拼接（**`Concat`**），保留完整特征后再交由 `C3` 完成通道压缩与跨尺度融合；
- Neck 中所有 `C3` 模块均设置 **`shortcut=False`**（去掉残差直连，专注融合拼接后的异源特征），且在 `yolov5s` 中重复次数均为 `n=1`（`round(3 * 0.33) = 1`）。

### FPN + PAN 数据流图

```mermaid
flowchart TD
    subgraph Backbone_Out["Backbone 输出"]
        BL4["L4 (P3): (bs, 128, 80, 80)"]
        BL6["L6 (P4): (bs, 256, 40, 40)"]
        BL9["L9 (P5): (bs, 512, 20, 20)"]
    end

    subgraph FPN["自顶向下 FPN (L10 ~ L17)"]
        L10["L10: Conv 1x1 | (bs, 256, 20, 20)"]
        L11["L11: Upsample x2 | (bs, 256, 40, 40)"]
        L12["L12: Concat | (bs, 512, 40, 40)"]
        L13["L13: C3(n=1, shortcut=False) | (bs, 256, 40, 40)"]
        L14["L14: Conv 1x1 | (bs, 128, 40, 40)"]
        L15["L15: Upsample x2 | (bs, 128, 80, 80)"]
        L16["L16: Concat | (bs, 256, 80, 80)"]
        L17["L17: C3(n=1, shortcut=False) | (bs, 128, 80, 80)"]
    end

    subgraph PAN["自底向上 PAN (L18 ~ L23)"]
        L18["L18: Conv 3x3 s=2 | (bs, 128, 40, 40)"]
        L19["L19: Concat | (bs, 256, 40, 40)"]
        L20["L20: C3(n=1, shortcut=False) | (bs, 256, 40, 40)"]
        L21["L21: Conv 3x3 s=2 | (bs, 256, 20, 20)"]
        L22["L22: Concat | (bs, 512, 20, 20)"]
        L23["L23: C3(n=1, shortcut=False) | (bs, 512, 20, 20)"]
    end

    BL9 --> L10
    L10 --> L11
    L11 --> L12
    BL6 -.-> L12
    L12 --> L13
    L13 --> L14
    L14 --> L15
    L15 --> L16
    BL4 -.-> L16
    L16 --> L17

    L17 --> L18
    L18 --> L19
    L14 -.-> L19
    L19 --> L20
    L20 --> L21
    L21 --> L22
    L10 -.-> L22
    L22 --> L23

    L17 ==> DET3["Detect P3 (stride=8, 小目标)"]
    L20 ==> DET4["Detect P4 (stride=16, 中目标)"]
    L23 ==> DET5["Detect P5 (stride=32, 大目标)"]
```

### Neck 逐层维度表（Layer 10 ~ Layer 23）

| Layer | 来源 | 模块与参数（YOLOv5s 缩放后） | 输出维度 | 路径 / 说明 |
| :---: | :---: | :--- | :--- | :--- |
| L10 | L9 | `Conv(512, 256, k=1, s=1)` | `[bs, 256, 20, 20]` | FPN 降维，**保留给 L22 拼接** |
| L11 | L10 | `Upsample(scale_factor=2, mode='nearest')` | `[bs, 256, 40, 40]` | FPN 2× 最近邻上采样 |
| L12 | `[L11, L6]` | `Concat(dim=1)` | `[bs, 512, 40, 40]` | 通道拼接 `256 + 256` |
| L13 | L12 | `C3(512, 256, n=1, shortcut=False)` | `[bs, 256, 40, 40]` | FPN 融合（P4 中间特征） |
| L14 | L13 | `Conv(256, 128, k=1, s=1)` | `[bs, 128, 40, 40]` | FPN 降维，**保留给 L19 拼接** |
| L15 | L14 | `Upsample(scale_factor=2, mode='nearest')` | `[bs, 128, 80, 80]` | FPN 2× 最近邻上采样 |
| L16 | `[L15, L4]` | `Concat(dim=1)` | `[bs, 256, 80, 80]` | 通道拼接 `128 + 128` |
| L17 | L16 | `C3(256, 128, n=1, shortcut=False)` | **`[bs, 128, 80, 80]`** | **输出 P3 → Detect（小目标）** |
| L18 | L17 | `Conv(128, 128, k=3, s=2, p=1)` | `[bs, 128, 40, 40]` | PAN 2× 下采样 |
| L19 | `[L18, L14]` | `Concat(dim=1)` | `[bs, 256, 40, 40]` | 通道拼接 `128 + 128` |
| L20 | L19 | `C3(256, 256, n=1, shortcut=False)` | **`[bs, 256, 40, 40]`** | **输出 P4 → Detect（中目标）** |
| L21 | L20 | `Conv(256, 256, k=3, s=2, p=1)` | `[bs, 256, 20, 20]` | PAN 2× 下采样 |
| L22 | `[L21, L10]` | `Concat(dim=1)` | `[bs, 512, 20, 20]` | 通道拼接 `256 + 256` |
| L23 | L22 | `C3(512, 512, n=1, shortcut=False)` | **`[bs, 512, 20, 20]`** | **输出 P5 → Detect（大目标）** |

### Neck 输出汇总（衔接 Head）

| 输出特征图 | 来源层 | 张量维度 | 下采样步长 (stride) | 适用检测尺度 |
| :---: | :---: | :--- | :---: | :--- |
| **P3** | L17 | `[bs, 128, 80, 80]` | 8 | 小目标 |
| **P4** | L20 | `[bs, 256, 40, 40]` | 16 | 中目标 |
| **P5** | L23 | `[bs, 512, 20, 20]` | 32 | 大目标 |

## head (detect layer)
yolov5s 模型的检测头的输入有3个tensor，维度分别是:
- P3 `[bs, 128, 80, 80]`
- P4 `[bs, 256, 40, 40]`
- P5 `[bs, 512, 20, 20]`

在 Detect.forward(x) 中，训练与推理阶段的输出形态有所不同：

训练阶段（Training Mode）：

  直接返回上述 3 个张量组成的列表：`[[bs, 3, 80, 80, 85], [bs, 3, 40, 40, 85], [bs, 3, 20, 20, 85]]`，送入损失函数（CIoU Loss + BCE Loss）计算误差。

推理阶段（Eval Mode）：

  模型会对每个尺度的预测值执行 Sigmoid 映射和网格坐标解码（Grid Decoding），消除跨网格敏感度：
  - 中心点坐标：\\(b_x = (2 \cdot \sigma(t_x) - 0.5 + c_x) \times stride\\)，\\(b_y = (2 \cdot \sigma(t_y) - 0.5 + c_y) \times stride\\)
  - 宽高尺寸：\\(b_w = p_w \cdot (2 \cdot \sigma(t_w))^2\\)，\\(b_h = p_h \cdot (2 \cdot \sigma(t_h))^2\\)
  - 置信度与类别：\\(\text{conf} = \sigma(t_{obj})\\)，\\(\text{cls\_prob} = \sigma(t_{cls})\\)

  解码完成后，将三个尺度的预测框全部展平并在维度 1 上拼接：
  - P3 预测框数量：\\(3 \times 80 \times 80 = 19,200\\)
  - P4 预测框数量：\\(3 \times 40 \times 40 = 4,800\\)
  - P5 预测框数量：\\(3 \times 20 \times 20 = 1,200\\)

最终推理输出维度：`[B, 25200, 85]`，随后送入 NMS（非极大值抑制）过滤重叠框。

```python
def forward(self, x):
    z = []  # inference output
    # 3 层 anchor, 每一层有3个anchor(w, h)
    for i in range(self.nl):
        # x = [tensor P3, tensor P4, tensor P5]
        x[i] = self.m[i](x[i])  # 1x1 conv
        bs, _, ny, nx = x[i].shape
        # (bs,255,20,20) --> (bs,3,85,20,20) --> (bs,3,20,20,85)   85 = (x, y, w, h, obj_conf, cls0, cls1 ...) , stride =32
        # (bs,255,40,40) --> (bs,3,85,40,40) --> (bs,3,40,40,85)   85 = (x, y, w, h, obj_conf, cls0, cls1 ...) , stride =16
        # (bs,255,80,80) --> (bs,3,85,80,80) --> (bs,3,80,80,85)   85 = (x, y, w, h, obj_conf, cls0, cls1 ...) , stride =8
        x[i] = x[i].view(bs, self.na, self.no, ny, nx).permute(0, 1, 3, 4, 2).contiguous()

        if not self.training:  # inference
            if self.dynamic or self.grid[i].shape[2:4] != x[i].shape[2:4]:
                # grid = [1, na, ny, nx, 2], each grid cell index - 0.5, 
                # anchor_grid = [1, na, ny, nx, 2], each anchor (w*h), unit: origin image pixel
                self.grid[i], self.anchor_grid[i] = self._make_grid(nx, ny, i)

            if isinstance(self, Segment):  # (boxes + masks)
                xy, wh, conf, mask = x[i].split((2, 2, self.nc + 1, self.no - self.nc - 5), 4)
                xy = (xy.sigmoid() * 2 + self.grid[i]) * self.stride[i]  # xy
                wh = (wh.sigmoid() * 2) ** 2 * self.anchor_grid[i]  # wh
                y = torch.cat((xy, wh, conf.sigmoid(), mask), 4)
            else:  # Detect (boxes only)
                # x[i] = [bs, 3, ny, nx, 85] --> [bs, 3, ny, nx, 85] --> [bs, 3, ny, nx, 2], [bs, 3, ny, nx, 2], [bs, 3, ny, nx, 81]
                xy, wh, conf = x[i].sigmoid().split((2, 2, self.nc + 1), 4)
                # (-inf, inf) sigmod -> (0, 1), x2 -> (0, 2), +(cell_idx-0.5) ->  (cell_idx-0.5, cell_idx+1.5)
                # * stride -> real img pix coordinate
                xy = (xy * 2 + self.grid[i]) * self.stride[i]  # xy
                # (-inf, inf) sigmod -> (0, 1), x2 -> (0, 2), **2 -> (0, 4), * anchor_grid(w, h) -> real w, h
                # wh shape = [bs, 3, ny, nx, 2]
                wh = (wh * 2) ** 2 * self.anchor_grid[i]  # wh
                # y shape = [bs, 3, ny, nx, 85]
                y = torch.cat((xy, wh, conf), 4)
            # [bs, 3*ny*nx, 85]
            # last z = [[bs, 3*ny*nx, 85], [bs, 3*ny*nx, 85], [bs, 3*ny*nx, 85]]
            z.append(y.view(bs, self.na * nx * ny, self.no))
    # torch.cat(z, 1) shape = [bs, 3*ny*nx+3*ny*nx+3*ny*nx, 85]
    return x if self.training else (torch.cat(z, 1),) if self.export else (torch.cat(z, 1), x)
```

###  NMS(非极大值抑制)
前面已经说到了检测头层，输出tensor: `[bs, 25200, 85]`，接下来需要对这25200个ROI框进行去重，注意这里的85表示`(x,y,w,h, obj_conf, cls0, cls1, ....)`，并且`x, y, w, h`都已经统一了单位，以原始输入640x640为坐标参照。
首先第一步，删除obj_conf置信度低于阈值的框：
```python
xc = prediction[..., 4] > conf_thres  # prediction shape = [bs, 25200, 85], 最后一个维度的第5列指的就是obj_conf
# xc shape = [bs, 25200]

for xi, x in enumerate(prediction):  # image index, image inference
    x = x[xc[xi]]  # confidence
    # x shape = [0~25200, 85], drop obj confidence < conf_thres
```
第二部， 把obj_conf乘到每一个分类置信度上：
```python
# Compute conf
x[:, 5:] *= x[:, 4:5]  # conf = obj_conf * cls_conf
```
第三步，计算ROI左上和右下角点坐标：
```python
box = xywh2xyxy(x[:, :4]) # shape = [0~25200, 4], 4表示 x0, y0, x1, y1
```
第四步，对每一个ROI框，只保留cls分值最大的那个得分
```python
conf, j = x[:, 5:mi].max(1, keepdim=True) # conf = [0~25200, 1], j = [0~25200, 1], 分别表示最大置信度，最大置信度对应的cls
x = torch.cat((box, conf, j.float(), mask), 1)[conf.view(-1) > conf_thres] # 再次合并起来，得到 [0~25200, 6]
```
第五步，根据置信度排序：
```python
x = x[x[:, 4].argsort(descending=True)]  # 仍然还是[0~25200, 6]
```
第六步，核心NMS，这里来的关键一步是对boxes坐标根据cls类别做偏移，这样的话，如果ROI框它的类别不同，那么它们之间的IOU就一定是0，不会被去重：
```python
# Batched NMS
c = x[:, 5:6] * (0 if agnostic else max_wh)  # 类别 * 7680
boxes, scores = x[:, :4] + c, x[:, 4]  # boxes 根据类别做偏移，置信度不变
i = torchvision.ops.nms(boxes, scores, iou_thres)  # NMS
# NMS的算法如下，首先找到分值最高的box，然后计算其它box和它的IOU，如果IOU > thr, 则移除这些box，下一轮，从剩余的box（上一轮分值最高的那个box要排除掉）中找分最高的box，继续计算IOU，重复这个过程
# i表示去重后的box索引集合
if i.shape[0] > max_det:  # limit detections
    i = i[:max_det]
#默认关闭。开启后不是简单删框，而是把所有与保留框重叠的框按 IoU×分数加权平均，得到更平滑的框坐标，代价是速度慢。
if merge and (1 < n < 3E3):  # Merge NMS (boxes merged using weighted mean)
    # update boxes as boxes(i,4) = weights(i,n) * boxes(n,4)
    iou = box_iou(boxes[i], boxes) > iou_thres  # iou matrix
    # 这里的iou返回的(i, n) bool tensor，表示两两box的iou是否大于阈值
    weights = iou * scores[None]  # box weights， (i, n) * (n) 广播乘(i, n)
    # x0, y0, x1, y1加权平均计算
    x[i, :4] = torch.mm(weights, x[:, :4]).float() / weights.sum(1, keepdim=True)  # merged boxes
    if redundant:
        i = i[iou.sum(1) > 1]  # require redundancy
```
第七步，输出：
```python
output = [torch.zeros((0, 6 + nm), device=prediction.device)] * bs # 创建输出
for xi, x in enumerate(prediction):
    ....
    output[xi] = x[i] # i 是mask tensor, 结果shape = [0~25200, 6]
```

## 损失函数（CIoU Loss + BCE Loss）

训练阶段，`Detect` 直接输出三个尺度的原始预测张量（未经 Sigmoid 解码）：`p = [P3, P4, P5]`，形状分别为 `[bs, 3, 80, 80, 85]`、`[bs, 3, 40, 40, 85]`、`[bs, 3, 20, 20, 85]`。在 YOLOv5（`utils/loss.py` 中的 `ComputeLoss`）里，总损失由**定位损失、目标置信度损失、分类损失**三部分加权组成：

$$
\mathcal{L}\_{\text{total}} = \left(\lambda\_{\text{box}} \mathcal{L}\_{\text{box}} + \lambda\_{\text{obj}} \mathcal{L}\_{\text{obj}} + \lambda\_{\text{cls}} \mathcal{L}\_{\text{cls}}\right) \times bs
$$

| 损失项 | 计算方式 | 参与计算的样本 | 默认权重（`hyp.scratch-low.yaml`） |
| :--- | :--- | :--- | :---: |
| 定位损失 \\(\mathcal{L}\_{\text{box}}\\) | **CIoU Loss** | 仅**正样本** | `box = 0.05` |
| 目标置信度损失 \\(\mathcal{L}\_{\text{obj}}\\) | **BCEWithLogitsLoss** | **全部网格（正 + 负样本）** | `obj = 1.0` |
| 分类损失 \\(\mathcal{L}\_{\text{cls}}\\) | **BCEWithLogitsLoss** | 仅**正样本** | `cls = 0.5` |

### 1. 正负样本分配（`build_targets`）

在计算损失前，YOLOv5 会先通过两步策略把每个 GT 框分配到对应的特征层、anchor 和网格上：

1. **宽高比筛选 Anchor**
   将 GT 宽高 \\((w\_{gt}, h\_{gt})\\) 缩放到当前特征图尺度后，与该层的 3 个 anchor \\((w\_a, h\_a)\\) 计算宽、高双向比值，满足以下条件即视为匹配成功（默认阈值 `anchor_t = 4.0`）：

$$
\max\left(\frac{w\_{gt}}{w\_a}, \frac{w\_a}{w\_{gt}}, \frac{h\_{gt}}{h\_a}, \frac{h\_a}{h\_{gt}}\right) < \text{thr} \quad (\text{默认 } \text{thr} = 4.0)
$$

   这与前文 Head 解码中 \\(b\_w = p\_w \cdot (2\sigma(t\_w))^2 \in (0, 4p\_w)\\) 的缩放上限严格对应。只要满足比例条件，**同一个 GT 可以同时匹配多个 anchor，甚至跨多个检测层匹配**。

2. **跨网格扩充正样本（3 网格分配）**
   由于中心点偏移的解码范围是 \\(2\sigma(t\_x) - 0.5 \in (-0.5, 1.5)\\)，单个网格可以预测到相邻半格内的目标中心。因此除 GT 中心所在网格 `(i, j)` 外，YOLOv5 会根据中心点小数偏移 \\((g\_x \bmod 1, g\_y \bmod 1)\\)，在左/右方向取最近 1 格、在上/下方向取最近 1 格（不超出特征图边界），共最多 **3 个网格**同时作为正样本。这显著增加了正样本数量、加快了收敛，并消除了网格边界敏感度。

### 2. 定位损失：CIoU Loss（\\(\mathcal{L}\_{\text{box}}\\)）

定位损失**仅在正样本上计算**。先将正样本对应的预测值按 Head 规则解码到当前网格局部坐标系：
- `pxy = pxy.sigmoid() * 2 - 0.5`
- `pwh = (pwh.sigmoid() * 2) ** 2 * anchors[i]`

再与 GT 框计算 **CIoU（Complete IoU）Loss**：

$$
\text{CIoU} = \text{IoU} - \frac{\rho^2(\mathbf{b}, \mathbf{b}^{gt})}{c^2} - \alpha v, \qquad \mathcal{L}\_{\text{CIoU}} = 1 - \text{CIoU}
$$

其中长宽比一致性度量 \\(v\\) 和动态权衡系数 \\(\alpha\\) 定义为：

$$
v = \frac{4}{\pi^2}\left(\arctan\frac{w^{gt}}{h^{gt}} - \arctan\frac{w}{h}\right)^2, \qquad \alpha = \frac{v}{(1 - \text{IoU}) + v + \epsilon}
$$

CIoU 同时约束了目标框回归的三个几何要素：
- **重叠面积（\\(\text{IoU}\\)）**：衡量预测框与 GT 框的重叠程度；
- **中心点距离（\\(\rho^2 / c^2\\)）**：\\(\rho(\mathbf{b}, \mathbf{b}^{gt})\\) 为两框中心欧氏距离，\\(c\\) 为最小外接矩形的对角线长度，即使两框完全不相交也能提供有效梯度；
- **长宽比一致性（\\(\alpha v\\)）**：约束预测框与 GT 框的宽高比例趋于一致。源码中 \\(\alpha\\) 在 `torch.no_grad()` 下计算，不参与反向传播求导。

### 3. 目标置信度损失：Objectness Loss（\\(\mathcal{L}\_{\text{obj}}\\)）

置信度损失在**全部网格（正样本 + 负样本）**上使用 `BCEWithLogitsLoss`（内部融合 Sigmoid 与二元交叉熵，数值更稳定）：

$$
\text{BCEWithLogits}(z, y) = -\left[y \cdot \log\sigma(z) + (1 - y) \cdot \log(1 - \sigma(z))\right]
$$

YOLOv5 在这里有两个关键设计：
- **IoU 感知软标签**：负样本目标值为 `0`；正样本目标值默认不直接置为 `1`，而是使用预测框与 GT 框的实际 CIoU 值：`iou.detach().clamp(0)`（默认 `gr = 1.0`）。这样模型输出的 `obj_conf` 会直接反映框回归的质量，与推理阶段 NMS 按置信度排序的目标对齐。
- **三尺度平衡系数**：P3（`80×80`）、P4（`40×40`）、P5（`20×20`）的网格数量比为 `16 : 4 : 1`，为避免小目标层梯度占比过大，对三层 `BCEobj` 分别乘以 `balance = [4.0, 1.0, 0.4]`：

$$
\mathcal{L}\_{\text{obj}} = 4.0 \cdot \mathcal{L}\_{\text{obj}}^{P3} + 1.0 \cdot \mathcal{L}\_{\text{obj}}^{P4} + 0.4 \cdot \mathcal{L}\_{\text{obj}}^{P5}
$$

### 4. 分类损失：Classification Loss（\\(\mathcal{L}\_{\text{cls}}\\)）

分类损失**仅在正样本上计算**（当 `nc > 1` 时）。与传统 Softmax + CrossEntropy 不同，YOLOv5 对 COCO 的 80 个类别**各自独立使用 `BCEWithLogitsLoss`**，从而天然支持多标签分类场景（同一目标框可同时具备多个类别属性）。

标签构建支持可选的 **Label Smoothing**：`cp = 1.0 - 0.5 * eps`、`cn = 0.5 * eps`；默认 `eps = 0.0`，即标准的 `0 / 1` 标签。

### 5. 核心实现代码（`ComputeLoss.__call__`）

以下为 Ultralytics YOLOv5 v7.0 `utils/loss.py` 的精简核心流程：

```python
class ComputeLoss:
    def __call__(self, p, targets):
        # p: [P3, P4, P5]，每个元素形状为 [bs, 3, ny, nx, 85]
        lcls = torch.zeros(1, device=self.device)
        lbox = torch.zeros(1, device=self.device)
        lobj = torch.zeros(1, device=self.device)
        # 宽高比筛选 anchor + 3 网格正样本扩充
        tcls, tbox, indices, anchors = self.build_targets(p, targets)

        for i, pi in enumerate(p):
            b, a, gj, gi = indices[i]  # image_idx, anchor_idx, grid_y, grid_x
            tobj = torch.zeros(pi.shape[:4], dtype=pi.dtype, device=self.device)
            n = b.shape[0]  # 当前层正样本总数
            if n:
                # 仅取出正样本对应的预测值
                pxy, pwh, _, pcls = pi[b, a, gj, gi].split((2, 2, 1, self.nc), 1)

                # 1) 定位损失: CIoU Loss
                pxy = pxy.sigmoid() * 2 - 0.5
                pwh = (pwh.sigmoid() * 2) ** 2 * anchors[i]
                pbox = torch.cat((pxy, pwh), 1)
                iou = bbox_iou(pbox, tbox[i], CIoU=True).squeeze()
                lbox += (1.0 - iou).mean()

                # IoU 感知软标签（默认 self.gr = 1.0，即直接取 iou）
                iou = iou.detach().clamp(0).type(tobj.dtype)
                tobj[b, a, gj, gi] = (1.0 - self.gr) + self.gr * iou

                # 2) 分类损失: BCEWithLogitsLoss（仅正样本）
                if self.nc > 1:
                    t = torch.full_like(pcls, self.cn, device=self.device)
                    t[range(n), tcls[i]] = self.cp
                    lcls += self.BCEcls(pcls, t)

            # 3) 目标置信度损失: BCEWithLogitsLoss（全部网格）+ 尺度平衡
            obji = self.BCEobj(pi[..., 4], tobj)
            lobj += obji * self.balance[i]  # balance = [4.0, 1.0, 0.4]

        lbox *= self.hyp["box"]  # 0.05
        lobj *= self.hyp["obj"]  # 1.0
        lcls *= self.hyp["cls"]  # 0.5
        bs = tobj.shape[0]
        return (lbox + lobj + lcls) * bs, torch.cat((lbox, lobj, lcls)).detach()
```

