# FunDiff · Burgers 方程条件重建

本仓库基于 Sifan Wang 等人的 FunDiff，将 Burgers 方程条件重建实验从 JAX/Flax 重构为 PyTorch。保留了带 PDE 约束和无 PDE 约束的两组 FunDiff，以及原项目的 Burgers 对照模型。网格扩散基线的去噪网络设计源自 FlaxDiff。[FunDiff 原始代码](https://github.com/sifanexisted/fundiff/tree/72942febcb155031f19306661164506bda3ae3cb) · [FlaxDiff](https://github.com/AshishKumar4/FlaxDiff)

## 仓库结构

```text
fundiff/
├── models/
│   ├── coordinate.py      # FunDiff 的函数自编码器、条件 DiT，以及 CViT 共用的坐标模型
│   ├── regression.py      # FNO、U-Net、ConvNeXt U-Net、ViT
│   ├── operators.py       # AViT、DPOT
│   ├── grid_diffusion.py  # 条件与无条件 DDPM 去噪网络
│   └── factory.py         # 模型配置与构建
├── data.py                # Burgers 数据读取、划分和降采样
├── physics.py             # 时空导数与 Burgers 方程残差
├── training.py            # 训练与微调
├── checkpoints.py         # 权重保存、恢复与 FAE/DiT 配对
├── sampling.py            # 潜空间和网格扩散采样
├── inference.py           # 从粗观测重建解场
├── evaluation.py          # 重建指标与可视化
└── __main__.py            # 训练和评估入口

burger_data.mat            # 本地实验数据
requirement.txt            # Python 依赖
```
