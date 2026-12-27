# PairLIE 复现与消融审计

[![Paper](https://img.shields.io/badge/Paper-CVPR%202023-blue)](https://openaccess.thecvf.com/content/CVPR2023/papers/Fu_Learning_a_Simple_Low-Light_Image_Enhancer_From_Paired_Low-Light_Instances_CVPR_2023_paper.pdf)
[![Upstream](https://img.shields.io/badge/Upstream-zhenqifu%2FPairLIE-lightgrey)](https://github.com/zhenqifu/PairLIE)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14%20%2B%20ROCm-EE4C2C)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB)](https://www.python.org/)

[PairLIE](https://github.com/zhenqifu/PairLIE)（CVPR 2023）的完整复现与消融审计，在 AMD ROCm 平台上跑通全流程，并补齐了论文有、代码没有的指标。

> Fu et al., *Learning a Simple Low-Light Image Enhancer From Paired Low-Light Instances*, CVPR 2023

---

## 结果

**复现**（LOL 15 对 / SICE 50 序列，指标口径与官方 `measure.py` 一致）

| 配置 | PSNR | SSIM | LPIPS | DeltaE | 论文 | 判定 |
|---|---|---|---|---|---|---|
| 官方权重 · LOL | 19.5139 | 0.7359 | 0.2477 | 10.80 | 19.51 / 0.736 / 0.248 / 10.80 | 完全对上 |
| **自训 400ep · LOL** | **19.4338** | **0.7367** | 0.2546 | 10.99 | 19.51 / 0.736 / 0.248 | 差 0.08 dB |
| 官方权重 · SICE | 21.3393 | 0.8434 | 0.2150 | 7.83 | 21.32 / 0.840 / 0.216 / 7.835 | 完全对上 |

训练 400 epoch 约 64 分钟。论文 Table 1 的 **DeltaE 列官方代码未实现**，本仓库手写 CIEDE2000 补上，并用 Sharma et al. (2005) 全部 34 组标准向量验证通过（最大绝对误差 4.95e-05）。

**消融**

| 配置 | 实现方式 | PSNR | SSIM | LPIPS | 论文 | 结论 |
|---|---|---|---|---|---|---|
| selftrain | 完整模型自训 400ep | 19.4338 | 0.7367 | 0.2546 | 19.51/0.736 | 基线 |
| **no_c** | 去掉 `C_loss` | **17.7423** | 0.5733 | 0.3756 | Setting A 17.70/0.567 | 与论文一致 |
| no_tv | 只去掉 `TV(L)` | 15.6017 | 0.6962 | 0.2957 | Setting C 14.69/0.684 | 保留了 `L0` 项，故偏高 |
| **no_pnet** | 去掉投影分支，`i = I` | **19.2965** | 0.7231 | 0.2964 | Setting B 19.50/0.724 | 最接近论文口径 |
| no_p | 字面只删 `L_P`，保留自由 P-Net | 6.6841 | 0.0846 | 1.0196 | Setting B 19.50/0.724 | **结构性塌缩** |

![消融结果](results/ablation_bars.png)

---

## 核心发现：删掉 `L_P` 为什么必然塌缩

P-Net 输出的投影图 `X` **只被 `L_P` 约束**，其余三项损失的目标全都是 `X`。删掉 `L_P` 后 `X` 成为自由变量，四步连锁：

```
① X 失去锚定            →  X → 0
② div 项 MSE(R, X/L.detach()) 把 R 拽向 0（L≈0.08，X/L 放大 12 倍）
③ rec 项 MSE(L·R, X) 自动满足（0 ≈ 0）
④ C_loss = MSE(R1, R2) 自动满足（两个 R 都是 0）
```

唯一不缩的是 `L`（有自己的锚 `max_rgb` + `TV`），留在 ≈0.084。最终 `I = L^0.14 · R → 0`，全黑。

逐 epoch 验证：ep20 = 7.19，ep40 = 6.86，**ep60 起固定 6.3798 / 0.0185 / 1.0196 再不动**。这不是训练不足，是目标函数层面的退化解。

论文 §3.3 只讨论了 `i = I` 这个反方向的平凡解，没有讨论 `i = 0`——而 `i = 0` 才是删掉 `L_P` 后真正发生的那个。官方仓库没有任何消融开关，因此 Table 2 的 Setting B 无法从公开代码直接验证。

**据此推断**：Setting B 的正确实现应是「去掉投影分支、直接用原图作为 `i`」（`i = I`），这样 Eq.(8) 的重建目标锚定原图，不存在零平凡解。按此实现（`no_pnet`）50ep 即达 19.30 / 0.723，与论文 19.50 / 0.724 吻合。

![定性对比](results/compare_grid.png)

---

## 相对原仓库的改动

### 消融开关

原仓库只能跑完整模型，没有消融能力。

- **`utils.py`**：`R_loss()` 新增 `use_tv` / `use_l0`。原本 `loss2 = MSE(L1, max_rgb1) + tv_loss(L1)` 写死，无法单独去掉其中一项。
- **`main.py`**：`--ablate {none,no_p,no_c,no_tv,no_prior,no_pnet}`，其中 `no_prior` 对应论文 Setting C，`no_pnet` 对应推断的 Setting B。

### 修复原仓库 bug

- **`measure.py`**：`name = item.split('/')[-1]` 在 Windows 下拿不到文件名（`glob` 返回反斜杠路径），改为 `os.path.basename(item)`。
- **`eval.py`**：`os.mkdir()` 在目录已存在时抛 `FileExistsError`，改为 `os.makedirs(..., exist_ok=True)`。

### ROCm 适配

- GPU 编号 `'3'` → `'0'`（原作者为多卡机器）。
- `eval.py` 的 `I = torch.pow(L, 0.2) * R` 硬编码，加 `--gamma` 参数（LOL 用 0.14，SICE 用 0.2）。
- 脚本开头统一注入 `MIOPEN_USER_DB_PATH` / `MIOPEN_CUSTOM_CACHE_DIR` / `MIOPEN_FIND_MODE` / `TORCH_HOME` / `TEMP` + `TMP`。其中 `TEMP` 是硬需求：用户 Temp 目录的 OneDrive 重解析点会让 HIP 在 `amdhip64_7.dll` 内以 `0xC0000005` 原生崩溃，必须在 `import torch` 之前重定向。

### 工程健壮性

| 项 | 问题 | 改法 |
|---|---|---|
| C1 | 塌缩无检测 | `_check_collapse()` 每 20 iter 查 `R.mean<0.05` 或 `X.mean<0.02`；`--abort_on_collapse` 可中止 |
| C2 | `--start_iter` 只改编号不加载权重 | `--start_iter>1` 或 `--resume` 真正 `load_state_dict`，找不到检查点直接报错 |
| C3 | checkpoint 只存 model | 额外写 `train_state_epoch_{N}.pt`（model+optimizer+scheduler+epoch），`epoch_*.pth` 保持纯 state_dict |
| C4 | 无 `__main__` 保护 | 顶层代码收进 `main()`，`import main` 不再启动训练 |
| C5 | 随机性不可控 | 加 `--deterministic`，默认保持原速度 |
| C6 | 结果记录缺 epoch 列 | `metrics.csv` 增 `epoch` 列，含幂等迁移与 `.bak` 备份 |

C1 阈值取 0.05 而非 0.01：实测 `no_p` 在 ep20 时 `R.mean≈0.065`（PSNR 7.19），用 0.01 要等到 ep60 才触发。同时避开误杀——`no_pnet` 的 `R.mean≈0.99` 但 `std≈0.002`（残差近常数），只用 `R.mean` 判断。

### 新增脚本

| 脚本 | 用途 |
|---|---|
| `run_experiments.py` | 批量 eval + 指标 + 写 CSV，支持 LOL / SICE，一条命令出表 |
| `measure_deltae.py` | 手写 CIEDE2000（`colour` / `skimage` 均未安装，不引新依赖） |
| `eval_trend.py` | 全检查点批量评估 + 画 PSNR/SSIM/LPIPS 趋势图 |
| `make_compare.py` | 生成定性对比图与消融柱状图 |
| `check_dataset.py` | 数据集结构校验（对照三个硬编码路径要求逐项检查） |
| `run_ablations.py` | 并行跑多个消融，各自独立显存 |
| `wait_and_eval.py` | 等主训练完成后自动评估 |
| `bench_train.py` | 训练耗时估算 |

---

## 快速开始

```bash
# 1) 数据集放到 .dataset/ 下，结构要求见 check_dataset.py
python check_dataset.py

# 2) 复现验证（用官方权重）
python run_experiments.py --config baseline --dataset LOL
python run_experiments.py --config baseline --dataset SICE

# 3) 从头训练
python main.py --nEpochs 400 --snapshots 20

# 4) 消融（以 no_pnet 为例）
python main.py --ablate no_pnet --nEpochs 400 --exp_name no_pnet
python run_experiments.py --config no_pnet

# 5) 查看已有结果 / DeltaE / 出图
python run_experiments.py --report
python measure_deltae.py
python eval_trend.py && python make_compare.py
```

---

## 环境

| 项 | 值 |
|---|---|
| GPU | AMD Radeon RX 7650 GRE（gfx1102, RDNA3, 7.98 GB） |
| PyTorch | `2.14.0+rocm10.2.0` |
| Python | 3.11.9 |
| 训练耗时 | 9.6–12.6 s/epoch，400 epoch ≈ 64 分钟 |

---

## 仓库结构

| 路径 | 说明 |
|---|---|
| `main.py` / `eval.py` / `measure.py` / `utils.py` | 改过的核心文件 |
| `net/net.py` / `data.py` / `dataset.py` | 与官方一致，未改动 |
| `run_experiments.py` 等 8 个脚本 | 新增工具链 |
| `results/metrics.csv` | 全部测量原始记录（含 epoch 列） |
| `results/deltae.csv` | DeltaE 结果 |
| `results/epoch_trend.{csv,png}` | 自训逐 epoch 趋势 |
| `results/compare_grid.png` | 定性对比 |
| `results/ablation_bars.png` | 三指标柱状图 + 论文参考线 |
| `交接文档.md` | 环境搭建与踩坑记录 |
| `成果总结.md` | 复现与消融的完整结论 |
| `遇到的困难.md` | 塌缩机理与论文核查 |

---

## 引用

```bibtex
@inproceedings{fu2023learning,
  title={Learning a Simple Low-Light Image Enhancer From Paired Low-Light Instances},
  author={Fu, Zhenqi and Yang, Yan and Tu, Xiaotong and Huang, Yue and Ding, Xinghao and Ma, Kai-Kuang},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={22252--22261},
  year={2023}
}
```
