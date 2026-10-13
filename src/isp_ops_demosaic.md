# HA demosaic
完整的demosaic分为两个算子：
1. raw插值完整的G planar
2. 重建R/B planar
## G interpolation
### 正向
![interp G](./assets/interp_G.png)

如上图所示，首先在R位置插值出G(B位置同理)：
$$
\hat{G}(i, j) =
\begin{cases}
    \hat{G_{h}}(i, j), & if (i,j) \in \Omega_{R} \cup \Omega_{B} & and & CL_{h}(i,j) < CL_{v}(i,j) \\\\
    \hat{G_{v}}(i, j), & if (i,j) \in \Omega_{R} \cup \Omega_{B} & and & CL_{h}(i,j) > CL_{v}(i,j) \\\\
    \frac{\hat{G_{h}}(i, j) + \hat{G_{v}}(i, j)}{2}, & if (i,j) \in \Omega_{R} \cup \Omega_{B} & and & CL_{h}(i,j) = CL_{v}(i,j) \\\\
    G(i,j), & if (i,j) \in \Omega_{Gr} \cup \Omega_{Gb}
\end{cases} \\\\
\hat{G_{h}}(i, j) = clamp(\frac{G(i,j-1) + G(i,j+1)}{2} + \frac{2 * R(i, j) - R(i, j-2) - R(i, j+2)}{4}, 0.0, 1.0) \\\\
\hat{G_{v}}(i, j) = clamp(\frac{G(i-1,j) + G(i+1,j)}{2} + \frac{2 * R(i, j) - R(i-2, j) - R(i+2, j)}{4}, 0.0, 1.0)
$$
这里的\\(CL_{h}(i,j), CL_{v}(i,j)\\)表示\\((i,j)\\)位置上的梯度，以上图的中心点\\(R(i, j)\\)为例：
$$
CL_{h}(i,j) = \vert R(i, j) - R(i, j-2) \vert + \vert R(i, j) - R(i, j+2) \vert + \vert Gr(i, j-1) - Gr(i, j+1) \vert \\\\
CL_{v}(i,j) = \vert R(i, j) - R(i-2, j) \vert + \vert R(i, j) - R(i+2, j) \vert + \vert Gb(i-1, j) - Gb(i+1, j) \vert
$$

### 反向
总结正向过程之后，反向求导就很简单了，如果 \\((i,j) \in \Omega_{Gr} \cup \Omega_{Gb}\\)
$$
\frac{\partial Loss}{\partial G(i,j)} = \frac{\partial Loss}{\partial \hat{G}(i, j)}
$$
如果`(i,j)`对应R像素位置，并且 \\(CL_{h}(i,j) < CL_{v}(i,j) \land \frac{G(i,j-1) + G(i,j+1)}{2} + \frac{2 * R(i, j) - R(i, j-2) - R(i, j+2)}{4} \in  \lbrack 0.0, 1.0 \rbrack\\)
$$
\frac{\partial Loss}{\partial G(i,j-1)} += \frac{1}{2} \cdot \frac{\partial Loss}{\partial \hat{G}(i, j)} \\\\
\frac{\partial Loss}{\partial G(i,j+1)} += \frac{1}{2} \cdot \frac{\partial Loss}{\partial \hat{G}(i, j)} \\\\
\frac{\partial Loss}{\partial R(i,j)} += \frac{1}{2} \cdot \frac{\partial Loss}{\partial \hat{G}(i, j)} \\\\
\frac{\partial Loss}{\partial R(i,j-2)} += \frac{-1}{4} \cdot \frac{\partial Loss}{\partial \hat{G}(i, j)} \\\\
\frac{\partial Loss}{\partial R(i,j+2)} += \frac{-1}{4} \cdot \frac{\partial Loss}{\partial \hat{G}(i, j)}
$$
如果 \\(CL_{h}(i,j) > CL_{v}(i,j) \land \frac{G(i-1,j) + G(i+1,j)}{2} + \frac{2 * R(i, j) - R(i-2, j) - R(i+2, j)}{4} \in  \lbrack 0.0, 1.0 \rbrack\\)
$$
\frac{\partial Loss}{\partial G(i-1,j)} += \frac{1}{2} \cdot \frac{\partial Loss}{\partial \hat{G}(i, j)} \\\\
\frac{\partial Loss}{\partial G(i+1,j)} += \frac{1}{2} \cdot \frac{\partial Loss}{\partial \hat{G}(i, j)} \\\\
\frac{\partial Loss}{\partial R(i,j)} += \frac{1}{2} \cdot \frac{\partial Loss}{\partial \hat{G}(i, j)} \\\\
\frac{\partial Loss}{\partial R(i-2,j)} += \frac{-1}{4} \cdot \frac{\partial Loss}{\partial \hat{G}(i, j)} \\\\
\frac{\partial Loss}{\partial R(i+2,j)} += \frac{-1}{4} \cdot \frac{\partial Loss}{\partial \hat{G}(i, j)}
$$
如果 \\(CL_{h}(i,j) = CL_{v}(i,j)\\)

- 如果 \\(\frac{G(i,j-1) + G(i,j+1)}{2} + \frac{2 * R(i, j) - R(i, j-2) - R(i, j+2)}{4} \in  \lbrack 0.0, 1.0 \rbrack\\)
$$
\frac{\partial Loss}{\partial G(i,j-1)} += \frac{1}{4} \cdot \frac{\partial Loss}{\partial \hat{G}(i, j)} \\\\
\frac{\partial Loss}{\partial G(i,j+1)} += \frac{1}{4} \cdot \frac{\partial Loss}{\partial \hat{G}(i, j)} \\\\
\frac{\partial Loss}{\partial R(i,j)} += \frac{1}{4} \cdot \frac{\partial Loss}{\partial \hat{G}(i, j)} \\\\
\frac{\partial Loss}{\partial R(i,j-2)} += \frac{-1}{8} \cdot \frac{\partial Loss}{\partial \hat{G}(i, j)} \\\\
\frac{\partial Loss}{\partial R(i,j+2)} += \frac{-1}{8} \cdot \frac{\partial Loss}{\partial \hat{G}(i, j)} \\\\
$$

- 如果 \\(\frac{G(i-1,j) + G(i+1,j)}{2} + \frac{2 * R(i, j) - R(i-2, j) - R(i+2, j)}{4} \in  \lbrack 0.0, 1.0 \rbrack\\)
$$
\frac{\partial Loss}{\partial G(i-1,j)} += \frac{1}{4} \cdot \frac{\partial Loss}{\partial \hat{G}(i, j)} \\\\
\frac{\partial Loss}{\partial G(i+1,j)} += \frac{1}{4} \cdot \frac{\partial Loss}{\partial \hat{G}(i, j)} \\\\
\frac{\partial Loss}{\partial R(i,j)} += \frac{1}{4} \cdot \frac{\partial Loss}{\partial \hat{G}(i, j)} \\\\
\frac{\partial Loss}{\partial R(i-2,j)} += \frac{-1}{8} \cdot \frac{\partial Loss}{\partial \hat{G}(i, j)} \\\\
\frac{\partial Loss}{\partial R(i+2,j)} += \frac{-1}{8} \cdot \frac{\partial Loss}{\partial \hat{G}(i, j)}
$$

也就是说对输出做遍历计算，每个输出的`Loss`都可以计算输入raw至多9个点的`Loss`，然后使用原子累加起来即可。B位置同理。

## R/B planar
以R通道为例(B通道同理):
![R interp](./assets/interp_R.png)

### 正向
第一步已经把G重建完整了，这里就可以直接用 \\(\hat{G}\\)
$$
\hat{R}(i, j) =
\begin{cases}
    \hat{R_{h}}(i, j), & if (i,j) \in \Omega_{Gr} \\\\
    \hat{R_{v}}(i, j), & if (i,j) \in \Omega_{Gb} \\\\
    \cdots, & if (i,j) \in \Omega_{B} \\\\
    R(i,j), & if (i,j) \in \Omega_{R}
\end{cases} \\\\
\hat{R_{h}}(i, j) = \frac{R(i,j-1) + R(i,j+1)}{2} + \frac{2 * \hat{G}(i, j) - \hat{G}(i, j-1) - \hat{G}(i, j+1)}{4} \\\\
\hat{R_{v}}(i, j) = \frac{R(i-1,j) + R(i+1,j)}{2} + \frac{2 * \hat{G}(i, j) - \hat{G}(i-1, j) - \hat{G}(i+1, j)}{4}
$$
对于B位置：
$$
\hat{R}(i, j) = 
\begin{cases}
    \hat{R_{n}}(i, j), & if (i,j) \in \Omega_{B} & and & CL_{n}(i,j) < CL_{p}(i,j) \\\\
    \hat{R_{p}}(i, j), & if (i,j) \in \Omega_{B} & and & CL_{n}(i,j) > CL_{p}(i,j) \\\\
    \frac{\hat{R_{p}}(i, j) + \hat{R_{n}}(i, j)}{2}, & if (i,j) \in \Omega_{B} & and & CL_{n}(i,j) = CL_{p}(i,j)
\end{cases} \\\\
\hat{R_{p}}(i, j) = \frac{R(i-1,j-1) + R(i+1,j+1)}{2} + \frac{2 * \hat{G}(i, j) - \hat{G}(i-1, j-1) - \hat{G}(i+1, j+1)}{4} \\\\
\hat{R_{n}}(i, j) = \frac{R(i-1,j+1) + R(i+1,j-1)}{2} + \frac{2 * \hat{G}(i, j) - \hat{G}(i-1, j+1) - \hat{G}(i+1, j-1)}{4} \\\\
CL_{p}(i,j) = \vert R(i-1,j-1) - R(i+1,j+1) \vert + \vert \hat{G}(i, j) - \hat{G}(i-1, j-1) \vert + \vert \hat{G}(i, j) - \hat{G}(i+1, j+1) \vert \\\\
CL_{n}(i,j) = \vert R(i-1,j+1) - R(i+1,j-1) \vert + \vert \hat{G}(i, j) - \hat{G}(i-1, j+1) \vert + \vert \hat{G}(i, j) - \hat{G}(i+1, j-1) \vert
$$

### 反向
这一步的输入是原始raw和重建后的\\(\hat{G}\\)，所以需要对两个输入求导，这一步的输出是R/B planar，遍历R/B输出分别求导累加即可，我们先以R planar为例(B同理)。
- 如果\\((i,j) \in \Omega_{Gr}\\)，需要对2个\\(R\\)，3个 \\(\hat{G}\\) 求导:

$$
\frac{\partial Loss}{\partial R(i,j-1)} += \frac{1}{2} \cdot \frac{\partial Loss}{\partial \hat{R}(i,j)} \\\\
\frac{\partial Loss}{\partial R(i,j+1)} += \frac{1}{2} \cdot \frac{\partial Loss}{\partial \hat{R}(i,j)} \\\\
\frac{\partial Loss}{\partial \hat{G}(i,j)} += \frac{1}{2} \cdot \frac{\partial Loss}{\partial \hat{R}(i,j)} \\\\
\frac{\partial Loss}{\partial \hat{G}(i,j-1)} += \frac{-1}{4} \cdot \frac{\partial Loss}{\partial \hat{R}(i,j)} \\\\
\frac{\partial Loss}{\partial \hat{G}(i,j+1)} += \frac{-1}{4} \cdot \frac{\partial Loss}{\partial \hat{R}(i,j)}
$$

- 如果\\((i,j) \in \Omega_{Gb}\\)，也需要对2个\\(R\\)，3个 \\(\hat{G}\\) 求导:

$$
\frac{\partial Loss}{\partial R(i-1,j)} += \frac{1}{2} \cdot \frac{\partial Loss}{\partial \hat{R}(i,j)} \\\\
\frac{\partial Loss}{\partial R(i+1,j)} += \frac{1}{2} \cdot \frac{\partial Loss}{\partial \hat{R}(i,j)} \\\\
\frac{\partial Loss}{\partial \hat{G}(i,j)} += \frac{1}{2} \cdot \frac{\partial Loss}{\partial \hat{R}(i,j)} \\\\
\frac{\partial Loss}{\partial \hat{G}(i-1,j)} += \frac{-1}{4} \cdot \frac{\partial Loss}{\partial \hat{R}(i,j)} \\\\
\frac{\partial Loss}{\partial \hat{G}(i+1,j)} += \frac{-1}{4} \cdot \frac{\partial Loss}{\partial \hat{R}(i,j)}
$$

- 如果\\((i,j) \in \Omega_{R}\\):

$$
\frac{\partial Loss}{\partial R(i,j)} += \frac{\partial Loss}{\partial \hat{R}(i,j)}
$$

- 如果\\((i,j) \in \Omega_{B}\\)，这里至多需要对9个点求导：
    - 如果 \\(CL_{n}(i,j) < CL_{p}(i,j)\\)
    $$
    \frac{\partial Loss}{\partial R(i-1,j+1)} += \frac{1}{2} \cdot \frac{\partial Loss}{\partial \hat{R}(i, j)} \\\\
    \frac{\partial Loss}{\partial R(i+1,j-1)} += \frac{1}{2} \cdot \frac{\partial Loss}{\partial \hat{R}(i, j)} \\\\
    \frac{\partial Loss}{\partial \hat{G}(i,j)} += \frac{1}{2} \cdot \frac{\partial Loss}{\partial \hat{R}(i, j)} \\\\
    \frac{\partial Loss}{\partial \hat{G}(i-1,j+1)} += \frac{-1}{4} \cdot \frac{\partial Loss}{\partial \hat{R}(i, j)} \\\\
    \frac{\partial Loss}{\partial \hat{G}(i+1,j-1)} += \frac{-1}{4} \cdot \frac{\partial Loss}{\partial \hat{R}(i, j)}
    $$
    - 如果 \\(CL_{n}(i,j) > CL_{p}(i,j)\\)
    $$
    \frac{\partial Loss}{\partial R(i-1,j-1)} += \frac{1}{2} \cdot \frac{\partial Loss}{\partial \hat{R}(i, j)} \\\\
    \frac{\partial Loss}{\partial R(i+1,j+1)} += \frac{1}{2} \cdot \frac{\partial Loss}{\partial \hat{R}(i, j)} \\\\
    \frac{\partial Loss}{\partial \hat{G}(i,j)} += \frac{1}{2} \cdot \frac{\partial Loss}{\partial \hat{R}(i, j)} \\\\
    \frac{\partial Loss}{\partial \hat{G}(i-1,j-1)} += \frac{-1}{4} \cdot \frac{\partial Loss}{\partial \hat{R}(i, j)} \\\\
    \frac{\partial Loss}{\partial \hat{G}(i+1,j+1)} += \frac{-1}{4} \cdot \frac{\partial Loss}{\partial \hat{R}(i, j)}
    $$
    - 如果 \\(CL_{n}(i,j) = CL_{p}(i,j)\\)
    $$
    \frac{\partial Loss}{\partial R(i-1,j+1)} += \frac{1}{4} \cdot \frac{\partial Loss}{\partial \hat{R}(i, j)} \\\\
    \frac{\partial Loss}{\partial R(i+1,j-1)} += \frac{1}{4} \cdot \frac{\partial Loss}{\partial \hat{R}(i, j)} \\\\
    \frac{\partial Loss}{\partial \hat{G}(i,j)} += \frac{1}{4} \cdot \frac{\partial Loss}{\partial \hat{R}(i, j)} \\\\
    \frac{\partial Loss}{\partial \hat{G}(i-1,j+1)} += \frac{-1}{8} \cdot \frac{\partial Loss}{\partial \hat{R}(i, j)} \\\\
    \frac{\partial Loss}{\partial \hat{G}(i+1,j-1)} += \frac{-1}{8} \cdot \frac{\partial Loss}{\partial \hat{R}(i, j)} \\\\
    \frac{\partial Loss}{\partial R(i-1,j-1)} += \frac{1}{4} \cdot \frac{\partial Loss}{\partial \hat{R}(i, j)} \\\\
    \frac{\partial Loss}{\partial R(i+1,j+1)} += \frac{1}{4} \cdot \frac{\partial Loss}{\partial \hat{R}(i, j)} \\\\
    \frac{\partial Loss}{\partial \hat{G}(i,j)} += \frac{1}{4} \cdot \frac{\partial Loss}{\partial \hat{R}(i, j)} \\\\
    \frac{\partial Loss}{\partial \hat{G}(i-1,j-1)} += \frac{-1}{8} \cdot \frac{\partial Loss}{\partial \hat{R}(i, j)} \\\\
    \frac{\partial Loss}{\partial \hat{G}(i+1,j+1)} += \frac{-1}{8} \cdot \frac{\partial Loss}{\partial \hat{R}(i, j)}
    $$
