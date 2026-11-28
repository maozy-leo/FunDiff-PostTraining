# Burgers 后训练

在项目根目录运行以下命令。三种方案使用同一个预训练 DiT 和它训练时配对的 FAE。加载时校验 FAE 文件的 SHA-256、模型结构和 PDE 分支。FAE 始终冻结。复现实验设计时使用 `without-pde` 配对，`with-pde` 配对可单独评测作参照。

```bash
conda activate myenv
export DIT=runs/fun-diff-runs/without-pde/dit/dit.pt.checkpoints/step-000100000.pt
export FAE=runs/fun-diff-runs/without-pde/fae/fae.pt.checkpoints/step-000100125.pt
export OUT=runs/post-training
mkdir -p "$OUT"
```

如果检查点放在其他目录，把 `DIT` 和 `FAE` 设为对应路径即可。

下文的 200 次更新、正则权重和缓存规模用于说明命令。实验时在固定的验证轨迹上选择这些值。模型的训练集边界从 DiT 检查点读取。先按轨迹分出验证和测试集，再生成各自的条件和噪声。

## 方案 1 和 2 · 终点物理微调

```bash
python post-training/finetune/train.py --method partial --scope block-head \
  --dit "$DIT" --fae "$FAE" --data burger_data.mat --output "$OUT/block-head.pt" \
  --steps 200 --flow-steps 100 --backprop-steps 2 --lambda-weight 1e-4

python post-training/finetune/train.py --method lora --rank 8 --alpha 8 \
  --dit "$DIT" --fae "$FAE" --data burger_data.mat --output "$OUT/lora.pt" \
  --steps 200 --flow-steps 100 --backprop-steps 2 --lambda-weight 1e-4
```

两组都用当前 DiT 做完整的 100 步 Euler 采样，物理损失在终点计算，反传经过最后两步。对比低秩约束时，直接微调使用 `--scope matched`，开放与 LoRA 对应的三层权重矩阵；`--scope head` 只训练输出头。LoRA 的正则化作用在缩放后的有效权重增量上，输出检查点包含合并后的普通 DiT 权重。默认 `--lambda-obs 0` 对应方案原目标，调大该参数可加入观测一致性对照。续训在同一输出和训练配置下使用 `--resume`，把 `--steps` 调为新的总步数。

## 方案 3 · 条件一步蒸馏

```bash
python post-training/distill/run.py cache --dit "$DIT" --fae "$FAE" \
  --data burger_data.mat --output "$OUT/cache" --factors 5 --samples 100 --draws 4 \
  --flow-steps 100

python post-training/distill/run.py train --dit "$DIT" --cache "$OUT/cache" \
  --output "$OUT/pure.pt" --steps 200

python post-training/distill/run.py train --dit "$DIT" --cache "$OUT/cache" \
  --init-from "$OUT/pure.pt" --output "$OUT/pure-control.pt" --steps 200

python post-training/distill/run.py train --dit "$DIT" --fae "$FAE" \
  --cache "$OUT/cache" --init-from "$OUT/pure.pt" --output "$OUT/physics-student.pt" \
  --steps 200 --pde-weight 0.01 --warmup-steps 50
```

缓存命令为同一条件生成多份噪声，并保存各自对应的 teacher 终点。纯蒸馏只训练一步 student 的配对 latent 均方误差。后两条命令从同一个纯蒸馏检查点分叉，各追加相同次数的更新，物理分支同时保留配对损失。推理时固定 flow 时间为零，计算 $\hat z=\varepsilon+f_\phi(\varepsilon,0,c)$，再用原 FAE 解码。

若要继续同一蒸馏阶段，令 `--resume` 和 `--output` 指向该阶段同一个文件，`--steps` 设为该阶段新的总更新数。所有训练命令都把进度和各项损失写入 `<output>.train.log`，定期原子更新 `<output>`，在最后一步也保存。单次重建可使用 `python post-training/distill/run.py predict --help`，支持传入显式噪声，查询点按物理时间、空间位置排列。

## 配对评测

```bash
python post-training/evaluate.py --dit "$OUT/physics-student.pt" --fae "$FAE" \
  --steps 1 --teacher "$DIT" --teacher-steps 100 --factor 5 --repeats 4 \
  --offset 0 --limit 100 --output "$OUT/student-validation.json" \
  --example "$OUT/student-example.npz"
```

保持轨迹范围、降采样因子、随机种子和重复数相同，将 `--dit` 分别替换为多步 teacher、一步 teacher、纯蒸馏 student 和物理 student，并设置实际使用的 Euler 步数。两个物理微调模型使用原来的多步设置。若有 400 条留出轨迹，可用 `--offset 0 --limit 100` 选超参数，再用 `--offset 100 --limit 300` 汇报结果。$d=1$ 时没有未观测点。检查陡峭前沿时，结合逐轨迹误差和同一条轨迹的重建剖面判读。

评测在每个时刻取最大空间差分幅度，分别对预测和真值做时间平均，两者的比值记为 `front_peak_slope_ratio`。数值偏低时，可用 NPZ 的 `reference`、`model` 和 `teacher` 检查前沿的位置和宽度。`latent_ms` 计时 latent 生成，`reconstruction_ms` 包含条件编码、采样和整场解码，两者均排除 PDE 指标计算。

以下命令可以在本地运行回归测试。

```bash
conda run -n myenv python -m pytest -q post-training
```
