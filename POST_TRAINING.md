# FunDiff 的三种物理约束后训练方案

从一对已训练的 `use_pde=False` FAE 和 DiT 出发。方案 1、2 研究在相同采样步数下能否降低物理残差、保住条件重建精度。方案 3 研究能否用一次网络前向复现多步生成，再用物理约束改善一步模型的输出。

| 方案 | 可训练参数 | 训练信号 | 推理时生成 latent 的开销 |
|---|---|---|---|
| 1. DiT 部分参数微调 | 选定的 DiT 层 | 终点 PDE 残差 + 权重偏移惩罚 | $N$ 次 DiT 前向 |
| 2. DiT 的 LoRA 微调 | 选定线性层的低秩适配器 | 终点 PDE 残差 + 有效权重增量惩罚 | 合并适配器后，$N$ 次 DiT 前向 |
| 3. 条件一步蒸馏 | 一步 student | 配对 latent 蒸馏损失 + 可延后加入的终点 PDE 残差 | 1 次 student 前向 |

## 共同设定

三种方案均冻结 FAE 的编码器 $E_0$ 和坐标解码器 $D$。给定粗观测 $y$，取条件 $c=E_0(y)$，采样高斯噪声 $\varepsilon$。原 FunDiff 用条件速度场 $v_\theta$ 从噪声积分到终点 latent：

$$
z_0=\varepsilon,\qquad
z_{i+1}=z_i+\frac{1}{N}v_\theta(z_i,i/N,c),
\qquad i=0,\ldots,N-1.
$$

$i/N$ 是 flow 的积分时间，$(t,x)$ 是 Burgers 场的物理坐标。给定终点 latent $z$，$D(z)$ 表示解码后的整个场，$D(z)(t,x)$ 是该场在查询点的取值。Burgers 方程的逐点残差为

$$
\mathcal R[u](t,x)
=\bigl(\partial_t u+u\,\partial_x u-\nu\,\partial_{xx}u\bigr)(t,x),
\qquad \nu=10^{-3}.
$$

PIDDM 与 PIRF 都在生成场上计算残差的平方范数。本文采用时空均方归一化，记单个场的残差 RMS 为 $R(D(z))$，训练使用其平方作为 PDE 损失。[PIDDM 式 (5)](https://arxiv.org/html/2505.22391v2#S3.SS2) · [PIRF 式 (7)](https://arxiv.org/html/2509.20570v1#S3.SS1)

$$
R^2(D(z))
:=\mathbb E_{(t,x)}\!\left[\bigl(\mathcal R[D(z)](t,x)\bigr)^2\right].
$$

训练时均匀抽取时空查询点，先逐点求残差的平方，再取平均。即使 $D$ 的参数冻结，也要保留 $R^2(D(z))$ 经 $D$ 回到 $z$ 的梯度。

## 方案 1 · 微调 DiT 的部分参数

从预训练权重 $\theta_0$ 初始化 DiT。首轮建议将**最后一个 FlowBlock 和输出头**作为可训练参数集合 $S$，以只更新输出头作为较小的对照组。记 $z_N(\theta;y,\varepsilon)$ 为当前 DiT 完整采样得到的终点，优化

$$
\mathcal L_1
=\mathbb E_{y,\varepsilon}\!\left[R^2(D(z_N))\right]
+\lambda_{\mathrm w}\sum_{p\in S}\lVert p-p_0\rVert_F^2 .
$$

$p_0$ 始终取自微调前的 checkpoint。第一项鼓励每个最终样本满足 PDE，第二项限制可训练参数偏离预训练解的幅度。

**每次更新的梯度路径**

1. 用当前 DiT 完整做 $N$ 步 Euler 前向。前 $N-K$ 步关闭梯度记录，在 $z_{N-K}$ 处截断计算图。
2. 最后 $K$ 步保留计算图，得到 $z_N$，解码并计算 $R^2(D(z_N))$。物理梯度经 $D$ 和这 $K$ 步回传，加上权重惩罚的梯度后更新 $S$。
3. 下一批观测与噪声用更新后的 DiT 重新采样。各步共享 DiT 权重，因此参数更新会影响下一条轨迹的全部 $N$ 步。

首轮可取 $N=100$、$K=2$，再比较 $K=1$。$K<N$ 时使用截断梯度，$K=N$ 时得到完整轨迹梯度。两种设置都在完整前向的终点计算物理残差。

## 方案 2 · 用 LoRA 微调 DiT

沿用方案 1 的采样、终点残差和末尾 $K$ 步反传。冻结全部原始 DiT 权重，在选定线性层 $\ell$ 上加入低秩增量：

$$
W_\ell=W_{\ell,0}+\Delta W_\ell,\qquad
\Delta W_\ell=\frac{\alpha_\ell}{r_\ell}B_\ell A_\ell.
$$

只优化适配器 $A_\ell,B_\ell$。将方案 1 的权重偏移惩罚写成实际作用于模型的增量，得到

$$
\mathcal L_2
=\mathbb E_{y,\varepsilon}\!\left[R^2(D(z_N))\right]
+\lambda_{\mathrm w}\sum_\ell
\left(\frac{\alpha_\ell}{r_\ell}\right)^2\lVert B_\ell A_\ell\rVert_F^2 .
$$

**正则项作用在 $\Delta W_\ell$ 上。** 对 $A_\ell$ 和 $B_\ell$ 分别施加 weight decay 会得到不同的目标。秩 $r_\ell$ 控制每层可修正的独立方向数，$\lambda_{\mathrm w}$ 控制有效权重的偏移幅度。

首轮建议适配最后一个 FlowBlock 的两层 MLP（`blocks[-1].mlp[0]`、`blocks[-1].mlp[2]`）和输出线性层 `output[1]`。取 $r=8$、$\alpha=8$，随机初始化 $A$、令 $B=0$，使初始模型与原 DiT 一致。在 `paper` 配置下共训练 16,384 个参数。若要单独衡量低秩约束的影响，可在方案 1 中开放相同三层的权重矩阵做对照。

## 方案 3 · 将条件噪声到终点 latent 的映射蒸馏成一步

**生成配对标签。** 固定原始 DiT 为 teacher。对训练观测 $y_i$ 计算 $c_i=E_0(y_i)$，为同一个条件采若干独立噪声 $\varepsilon_{ij}$，用 teacher 完整积分，缓存训练三元组

$$
(\varepsilon_{ij},c_i,z^T_{ij}),\qquad
z^T_{ij}=\operatorname{Euler}_{N}(v_{\theta_0},\varepsilon_{ij},c_i).
$$

上标 $T$ 表示 teacher。每个标签必须对应生成它的那份噪声和条件。若给同一条件下的独立噪声都配上同一个真实场编码，平方损失会鼓励 student 忽略噪声。

**训练一步 student。** 复制 DiT 骨干并用 teacher 初始化，首轮可训练整个 student。保留原有条件输入，固定 flow 时间为零，让网络预测从噪声到终点的总位移：

$$
\hat z=G_\phi(\varepsilon,c)=\varepsilon+f_\phi(\varepsilon,0,c).
$$

初始化时该映射等于原 DiT 的一步 Euler 输出。对形状为 $[L,d]$ 的单样本 latent，采用如下目标，其中 $s$ 是 **student 的参数更新次数**：

$$
\mathcal L_3(s)
=\mathbb E_{(\varepsilon,c,z^T)}
\left[
\frac{1}{Ld}\lVert \hat z-z^T\rVert_F^2
+\lambda_{\mathrm{PDE}}(s)\,R^2(D(\hat z))
\right].
$$

1. **纯蒸馏阶段**取 $\lambda_{\mathrm{PDE}}(s)=0$，用缓存标签学习一步映射。此时训练可以跳过 teacher 和 decoder。
2. **物理蒸馏阶段**从选定的纯蒸馏 checkpoint 继续，保留 latent 配对损失，将 $\lambda_{\mathrm{PDE}}(s)$ 设为正值或逐渐升至目标值。用冻结的 decoder 解码 student 输出，物理梯度直接回到一步 student。若希望从起点就加入 PDE，可将第一阶段长度设为零。
3. **推理**时由 $y$ 得到 $c$，采一次 $\varepsilon$，做一次 $G_\phi$ 前向得到 $\hat z$，再用 $D$ 在所需物理坐标上查询解。

## 实验比较

- **方案 1 与 2**固定测试观测、生成噪声和 $N$，与原始 $N$ 步 DiT 做配对比较。按相近的未观测点相对 $L^2$ 比较终点残差 RMS，并检查陡峭前沿是否被抹宽。
- **方案 3**比较原始 $N$ 步 teacher、原始 DiT 直接做一步、纯蒸馏 student 和加入 PDE 的 student。后两组从同一纯蒸馏 checkpoint 继续训练相同步数，分别报告师生配对误差、对真值的重建误差和 PDE 残差。
- 固定同一个 $y$ 改变 $\varepsilon$，比较 teacher 与 student 的样本间差异，以检查条件多样性。推理耗时分别记录 latent 生成与完整重建，因为三种方案都需要 FAE 编码和坐标解码。

方案 1、2 借鉴终点奖励反传和预训练权重正则。方案 3 将配对蒸馏及终点物理监督迁移到 FunDiff 的条件 latent 表示。具体层、秩和步数均为建议的实验起点。 [PIRF §3.3](https://arxiv.org/html/2509.20570v1#S3.SS3) · [LoRA](https://arxiv.org/abs/2106.09685) · [PIDDM §3.2](https://arxiv.org/html/2505.22391v2#S3.SS2)
