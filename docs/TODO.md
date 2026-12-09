# PRISM 开发与实验执行清单（TODO.md）

> **环境栈**：Python 3.12 + `uv` + PyTorch 2.x + Lightning 2.x + `CSVLogger`（无 WandB / TensorBoard）
> **状态图例**：`⬜` 待办 ｜ `🔄` 进行中 ｜ `✅` 已完成（每完成一项将 `⬜` 改为 `✅`）

---

## 第一节：任务总表

### Phase 0：工程初始化与环境适配
| ID | 任务名称 | 核心交付物 / 验收标准 | 状态 |
| :--- | :--- | :--- | :---: |
| **T0.1** | 初始化 `uv` Python 3.12 环境并克隆参考仓库 | `pyproject.toml`, `uv.lock`, `/Users/caiwang/Workspace/prism_refs/`（6 个参考仓库） | ✅ |
| **T0.2** | 迁移并适配 `TIP` 基础代码至 Lightning 2.x + Python 3.12 | `src/prism/models/backbones/`（已迁，见 `docs/T0.2_DIFF.md`）+ `CSVLogger` 通畅运行（已随 Stage 1 冒烟验证） | ✅ |
| **T0.3** | 实现连续特征精细编码（PLE/PLR）替换共享线性层 | `src/prism/models/backbones/num_embeddings.py` + `tests/test_num_embeddings.py` | ✅ |

### Phase 1：数据管线、缺失基准与全维度评测器
| ID | 任务名称 | 核心交付物 / 验收标准 | 状态 |
| :--- | :--- | :--- | :---: |
| **T1.1** | 构建 DVM（及可选 MIMIC/UKBB）图文配对数据集 | `src/prism/data/datasets.py`，直接读 `resized_DVM` 的 jpg | ✅ |
| **T1.2** | 构建 5 种缺失掩码生成与离线锁定脚本 | `src/prism/data/masking.py`, `scripts/01_prepare_masks.py` | ✅ |
| **T1.3** | 开发混合型插补全维度评测套件（点精度+分布+下游效用） | `src/prism/evaluation/` 全套指标脚本 | ✅ |

### Phase 2：立论动机探针实验（3天快速验证）
| ID | 任务名称 | 核心交付物 / 验收标准 | 状态 |
| :--- | :--- | :--- | :---: |
| **T2.1** | 复现原版 TIP 预训练权重并跑出连续+类别混合插补基准 | 原版 TIP 在 DVM 缺失率为 0.3/0.5/0.7 的基准表 | ⬜ |
| **T2.2** | 运行“ITC 视觉偏见”与“`HardNEG` 近邻撕裂”诊断实验 | 诊断对比数据与可视化图（论文 Motivation 图） | ⬜ |
| **T2.3** | 运行极简“纯图像 kNN”探针实验，验证检索插补天花板 | 验证检索在 `Price`/`Engine_size` 等非视觉列上的降误差幅度 | ⬜ |

### Phase 3：Stage 1 — 双空间非对称与软邻域检索器研发
| ID | 任务名称 | 核心交付物 / 验收标准 | 状态 |
| :--- | :--- | :--- | :---: |
| **T3.1** | 实现双空间非对称对比损失（`L_asym-itc` + `L_asym-tab`）+ EMA | `asym_contrastive.py`, `ema_wrapper.py` | ✅ |
| **T3.2** | 实现 ModernNCA 式软邻域匹配损失（`L_nca-itm` + SNS 采样） | `soft_nca_itm.py`, `memory_queue.py` | ✅ |
| **T3.3** | 跑通 Stage 1 预训练并构建离线检索缓存与检索单元测试 | `stage1_module.py`, `03_build_cache.py`, `test_leakage_mask.py` | 🔄 |

### Phase 4：Stage 2 — 视觉差异校准与渐进式 RA-MTR 研发
| ID | 任务名称 | 核心交付物 / 验收标准 | 状态 |
| :--- | :--- | :--- | :---: |
| **T4.1** | 实现“动态双空间粗排 + 观测交集精排”模块 | `index_manager.py`, `coarse_reranker.py`, `test_rerank_no_msk.py` | ⬜ |
| **T4.2** | 实现视觉/表格差异校准模块（`ΔI`, `ΔT`）与三维门控交互层 | `delta_calibration.py`, `interaction_3d.py`, `modality_gate.py` | ⬜ |
| **T4.3** | 实现残差 RA-MTR 头与两轮置信度渐进重检索调度器 | `ra_mtr_head.py`, `iterative_refiner.py`, `stage2_module.py` | ⬜ |
| **T4.4** | *(高阶冲顶会可选)* 接入条件混合流匹配/扩散解码头 | `flow_head.py`（支持多重插补与分布保真对比） | ⬜ |

### Phase 5：SOTA 横向对比、消融矩阵与论文可视化
| ID | 任务名称 | 核心交付物 / 验收标准 | 状态 |
| :--- | :--- | :--- | :---: |
| **T5.1** | 用 `uv` 隔离环境跑齐 2024–2026 插补与多模态 SOTA 基线 | ReMasker / DiffPuter / TabDiff / HyperImpute / DyMo 统一结果 | ⬜ |
| **T5.2** | 跑全核心消融矩阵与敏感性分析（`K` 值、掩码率、纯表检索对比） | 完整消融表数据与帕累托曲线 | ⬜ |
| **T5.3** | 生成论文定性 Case Study 可视化图（困难视角+邻居校准对比） | `visualization.py` 输出高清 PDF/PNG 图表 | ⬜ |

---

## 第二节：任务细节与代码参考指南

> **重要约定**：将所有需要借鉴的开源项目统一克隆到 `/Users/caiwang/Workspace/prism_refs/`，仅作参考与基线对比，**切勿直接复制它们的 `environment.yaml`**。
> **数据与产物路径**：原始数据在 `/backup01/caiwang/DVM`；预处理结果放 `/backup01/caiwang/prism/data/`；每次运行的配置快照、检查点与指标日志放 `/backup01/caiwang/prism/runs/<任务>/<名字>_<时间戳>/`，仓库内不生成数据产物。

---

### Phase 0：工程初始化与环境适配

#### T0.1 初始化 `uv` Python 3.12 环境并克隆参考仓库
* **具体操作**：
  1. 执行初始化与安装：
     ```bash
     uv init prism --python 3.12
     cd prism
     uv add torch torchvision lightning rtdl-num-embeddings albumentations hydra-core scikit-learn scipy pandas matplotlib pytest
     ```
  2. 在 `/Users/caiwang/Workspace/prism_refs/` 下克隆以下 6 个核心参考仓库以供对照阅读（与基线评测）：
     ```bash
     mkdir -p /Users/caiwang/Workspace/prism_refs && cd /Users/caiwang/Workspace/prism_refs
     git clone --depth 1 https://github.com/siyi-wind/TIP.git
     git clone --depth 1 https://github.com/yandex-research/tabular-dl-tabr.git
     git clone --depth 1 https://github.com/LAMDA-Tabular/TALENT.git
     git clone --depth 1 https://github.com/alps-lab/remasker.git
     git clone --depth 1 https://github.com/MinkaiXu/TabDiff.git
     git clone --depth 1 https://github.com/hengruizhang98/DiffPuter.git
     ```
     * `https://github.com/siyi-wind/TIP`（主架构与数据集脚本母本）
     * `https://github.com/yandex-research/tabular-dl-tabr`（检索差异 Value 模块与索引冻结）
     * `https://github.com/LAMDA-Tabular/TALENT`（ModernNCA 实现与 SNS 采样）
     * `https://github.com/alps-lab/remasker`（Re-masking 缺失训练与基线）
     * `https://github.com/MinkaiXu/TabDiff`（混合类型插补评估与扩散头参考）
     * `https://github.com/hengruizhang98/DiffPuter`（对比基线与混合指标参考）

#### T0.2 迁移并适配 `TIP` 基础代码至 Lightning 2.x + Python 3.12
* **具体参考**：`siyi-wind/TIP` 仓库下的 `models/`、`trainers/`、`configs/`。
* **移植与改造细节**：
  1. **骨干迁移**：将 `TIP/models/` 中的图像编码器（ResNet-50 特征图展平与投影）、`TabularTransformer`（含 `[CLS]`、`[MSK]`、列名嵌入 `U` 及非缺失自注意力掩码）与多模态交叉注意力交互层迁移到 `src/prism/models/backbones/`。
  2. **API 升级（Python 3.9/PL 1.6 $\to$ Python 3.12/PL 2.x）**：
     * 把 `import pytorch_lightning as pl` 统一改为 `import lightning as L`；
     * 将旧版 `training_epoch_end(self, outputs)` 改为新版在 `__init__` 里维护列表缓存并在 `on_train_epoch_end(self)` 中聚合清空；
     * 替换代码中可能存在的已废弃 NumPy 别名（如 `np.float` $\to$ `np.float64`，`np.int` $\to$ `np.int64`）。
  3. **极简日志配置**：在 Trainer 中彻底移除 `WandbLogger` 和 `TensorBoardLogger`，仅传入 `L.pytorch.loggers.CSVLogger(save_dir="/backup01/caiwang/prism/outputs", name=exp_name)`。

#### T0.3 实现连续特征精细编码（PLE/PLR）替换共享线性层
* **痛点**：原版 `TIP` 仅用一个共享线性层将所有连续特征投影到 `D` 维，难以应对汽车价格、临床指标等跨量纲、长尾分布特征的精细重建。
* **具体参考**：`rtdl-num-embeddings` 官方库（源自 `yandex-research/rtdl`）。
* **改造细节**：
  * 直接调用 `rtdl_num_embeddings.PeriodicEmbeddings`（PLR）或 `PiecewiseLinearEmbeddings`（PLE）替换 `tabular_encoder.py` 中对连续特征的共享线性投影；
  * 为避免不同量纲特征混淆，使用特征独立的 `PeriodicEmbeddings(n_features=N_con, d_embedding=D, lite=True)`（参考 **ModernNCA** 在 `LAMDA-Tabular/TALENT` 中使用的 `PLR-lite` 轻量配置），确保连续值微小波动能映射到可区分的高频嵌入。

---

### Phase 1：数据管线、缺失基准与全维度评测器

#### T1.1 构建图文配对数据集
* **具体参考**：
  * DVM 预处理参考 `siyi-wind/TIP` 中的 `data/create_dvm_dataset.ipynb`；图像直接读 `resized_DVM` 的 jpg，不转 `.npy`；
  * UKBB 预处理参考 `siyi-wind/TIP` 中的 `data/preprocess_ukbb/`（`filter_cardiac_tabular_feature.py`、`preprocess_cardiac_table.ipynb`、`create_image_tabular_split.ipynb`、`preprocess_cardiac_image.py`）；
  * 公共医疗数据补充建议：若暂无 UKBB 权限，按相同格式整理 `MIMIC-CXR + MIMIC-IV` 或 `ADNI`。
* **PRISM 关键改动**：
  * 在 `src/prism/data/datasets.py` 的 `__getitem__` 返回字典中，统一返回 `entity_id`（DVM 取 `Adv_ID`，MIMIC 取 `subject_id`，UKBB 取 `eid`），并保留官方非特征列 `Adv_ID`、`Genmodel_ID`、`Image_name`。

#### T1.2 构建 5 种缺失掩码生成与离线锁定脚本
* **具体参考**：
  * 结合 `siyi-wind/TIP` 的 `data/create_missing_mask.ipynb`（里面已经实现了 `RVM`、`RFM`、`MIFM`、`LIFM` 掩码生成逻辑）；
  * 结合 `alps-lab/remasker` 与 `hengruizhang98/DiffPuter` 中对 **MCAR / MAR / MNAR** 缺失机制的实现函数（通常使用基于逻辑回归/分位数截断生成 MAR 和 MNAR）。
* **PRISM 关键改动**：
  * 在 `scripts/01_prepare_masks.py` 中，提前生成验证集与测试集在缺失率 `{0.1, 0.3, 0.5, 0.7, 0.9}` 下的固定二值掩码矩阵并保存为 `.pt`，确保**所有基线和消融实验面对完全一模一样的缺失测试位置**；
  * 在 `src/prism/data/masking.py` 中实现训练期动态混合掩码器（每次前向采样掩码率在 0.15 到 0.85 之间，并随机切换 RVM 与 RFM），同时支持对含原生缺失的数据做 **Re-masking**（参考 `alps-lab/remasker`：仅在 `native_mask == 0` 的已观测位置施加人工掩码并计算 Loss）。

#### T1.3 开发混合型插补全维度评测套件
* **具体参考**：
  * 混合类型误差参考 `hengruizhang98/DiffPuter` 的评估脚本（连续列 MAE/RMSE + 离散列 Accuracy）；
  * 分布保真度参考 `MinkaiXu/TabDiff` 中的 `eval_impute.py` 与相关性矩阵误差计算；
  * 下游效用（Imputation Utility）参考 `siyi-wind/DyMo` 的 `datasets/IMI_imputed_data/` 下游评估流。
* **实现清单**：
  * `point_metrics.py`：分别汇报标准化尺度及反标准化真实物理尺度下的连续 `RMSE / MAE`，以及类别特征的 `Accuracy / Macro-F1`；
  * `distribution_metrics.py`：计算插补列与真实列之间的 `1-Wasserstein Distance` 以及列间皮尔逊相关性矩阵差异；
  * `utility_eval.py`：用固定随机种子在“插补后的完整训练集”上训练 `XGBoost`（或固定下游分类头），在测试集上评测分类 `Acc / AUC`。

---

### Phase 2：立论动机探针实验（3天快速验证）

#### T2.1–T2.3 诊断实验与 kNN 天花板探针
* **具体操作**：
  1. 在 `siyi-wind/TIP` 官方预训练代码基础上（或下载作者发布的 DVM 预训练权重），用 T1.3 的评测器跑出**原版 TIP 在“开启类别特征输入”和“全屏蔽类别特征”下的混合插补基准**。
  2. **诊断实验 1（ITC 视觉偏见）**：用原版 TIP 的 `g_t(T)` 和 `g_i(I)` 向量，在 DVM 上分别计算检索到的 Top-5 邻居与 Query 在 `Color`（视觉列）和 `Entry_prize`（非视觉列）上的重合度/误差，实证原版 ITC 丢失了非视觉结构。
  3. **诊断实验 2（`HardNEG` 撕裂验证）**：统计同型号同年份车辆在原版 TIP `F_[CLS]` 空间中的平均距离 vs 无 `HardNEG` 空间的距离，证明硬负样本惩罚撕裂了同类邻域。
  4. **诊断实验 3（极简 kNN 探针）**：直接冻结原版 TIP 的图像特征，用 `torch.topk` 找 Top-5 训练集样本平均其表格，观察 `Entry_prize`、`Engine_size` 的 RMSE 降幅，确认检索增强收益上限。

---

### Phase 3：Stage 1 — 双空间非对称与软邻域检索器研发

#### T3.1 实现双空间非对称对比损失与 EMA 锚点
* **具体参考**：`siyi-wind/TIP` 的损失计算与投影头结构（注意原版在 `trainers/pretraining.py` 中维护了投影头 `g_i, g_t` 及温度系数 0.1）。
* **编码细节**：
  * `ema_wrapper.py`：使用 `copy.deepcopy` 初始化 `theta_ema` 并设置 `requires_grad_(False)`，每个优化步后按动量 0.995 更新参数；
  * `asym_contrastive.py`：实现 `L_asym-itc`（在线残缺/强增强视图对齐 EMA 完整跨模态视图，直接替换原版对称 ITC）以及 `L_asym-tab`（纯表格编码器 `[CLS]` 经投影头对齐 EMA 完整表格 `[CLS]`，不经过图像，保住特有特征空间）。

#### T3.2 实现 ModernNCA 式软邻域匹配损失（`L_nca-itm` + SNS）
* **具体参考**：`LAMDA-Tabular/TALENT` 中的 **ModernNCA** 实现（核心逻辑包含 Stochastic Neighborhood Sampling 与基于距离的 Softmax 加权）。
* **改造细节**：
  * **从有监督标签迁移到自监督表格重建**：在 `memory_queue.py` 中维护一个大小为 `Q`（如 4096）的 FIFO 完整样本特征与原始表格队列（或结合当前 Batch 做 SNS 随机邻域采样，采样前必须按 `entity_id` 屏蔽当前 Query 本身）；
  * 在 `soft_nca_itm.py` 中，用 Query 的 `image` / `spec` 与队列候选按 `α·cos(spec) + (1-α)·cos(image)` 计算相似度（与 Stage 2 检索口径一致），经过 Softmax 得到软选择概率，加权邻居的真实连续特征与 One-hot 类别特征得到预测值，对 Query 被掩码的列计算 MSE + Cross-Entropy 损失：

$$\text{sim}_{qk} = \alpha(r_{\text{obs}})\cos(\boldsymbol{q}_{\text{spec}}^t, \boldsymbol{k}_{\text{spec}}^t) + \big(1-\alpha(r_{\text{obs}})\big)\cos(\boldsymbol{q}^i, \boldsymbol{k}^i)$$

$$p_{qk} = \frac{\exp(\text{sim}_{qk} / \tau_{\text{nca}})}{\sum_{l \in \hat{\mathcal{D}} \setminus \{q\}} \exp(\text{sim}_{ql} / \tau_{\text{nca}})}$$

#### T3.3 跑通 Stage 1 与离线检索缓存
* **具体操作**：
  * 训练 `stage1_module.py`（总损失 `L_asym-itc + L_asym-tab + λ * L_nca-itm`），通过 `CSVLogger` 记录三项损失曲线及验证集检索 Recall@5；
  * 编写 `scripts/03_build_cache.py`：用训练好的 `theta_ema` 编码全部训练集（Support Set），保存图像投影向量 `k_img`、特有表格向量 `k_tab_spec`、以及全局图像特征 `I_k`（用于 Stage 2 算 `ΔI`）；
  * 顺带用 PyTorch GPU `torch.topk` 为训练集预先算好屏蔽自身 `entity_id` 后的 Top-50 候选索引表并落盘（极大加速 Stage 2 训练！）；
  * 编写并运行 `tests/test_leakage_mask.py`，断言任何样本的 Top-50 候选中绝不包含同一 `entity_id`。

---

### Phase 4：Stage 2 — 视觉差异校准与渐进式 RA-MTR 研发

#### T4.1 实现“动态双空间粗排 + 观测交集精排”模块
* **具体参考**：`yandex-research/tabular-dl-tabr` 中的 `bin/tabr.py`（上下文检索与特征距离计算）及 `bin/tabr_scaling.py`（“context freeze”冻结粗排候选、仅对候选做精排与梯度回传的思路——与我们的 Stage 2 缓存 Top-50 思路完全契合！）。
* **实现细节**：
  * `coarse_reranker.py`：根据当前 Query 的观测率 `r_obs` 动态加权图像相似度与特有表格相似度，从 Top-50 候选池（或全库）快速排位；
  * **观测交集精排（关键！）**：利用掩码矩阵 `M_q` 定位 Query 非缺失列 `O_q`，**在矩阵运算上严格乘以 `(1 - M_q) * (1 - M_k)` 交集掩码**，仅在双方都有真实值的列上计算局部属性相似度，重排选出最终 Top-K（如 `K=5`）；若参考库在目标缺失列也存在原生缺失，则在汇总该列锚点时屏蔽无效邻居；
  * 编写 `tests/test_rerank_no_msk.py`，验证将 `[MSK]` 位置的数值随意改成极端值（如 `99999`）时，精排得分完全不变。

#### T4.2 实现视觉/表格差异校准模块与三维门控交互层
* **具体参考**：
  * `delta_calibration.py`：直接参考 `yandex-research/tabular-dl-tabr` 中 `tabr.py` 的 **Value Module**（计算 `K_q - K_k` 经过 `Linear -> Dropout -> ReLU -> Linear` 后加到 `T(Y_k)` 上）；
  * `modality_gate.py`：借鉴 `siyi-wind/STiL` 对共有与特有特征的解耦门控思想，按特征列输出门控权重 `σ(g_n)`。
* **实现细节**：
  * 计算全局视觉特征差 `ΔI = Proj(I_q - I_k)` 与已知列表格差 `ΔT = (1 - M_q) ⊙ (T_q - T_k)`，拼接后通过两层带残差和 LayerNorm 的 MLP 修正邻居完整表格嵌入 `T_k`，生成校准后的邻居 Value `v_k`；
  * 注意：**Stage 2 仅冻结 Stage 1 的检索编码向量，必须解冻当前分支的表格编码器 `Φ_t` 和交互层 `ψ`（`interaction_3d`） 参与微调**，以确保逐列 Token 表征得到充分激活；
  * 在 `interaction_3d.py` 中让每个特征 Token 通过 Cross-Attention 聚合 `{v_1, ..., v_K}` 得到 `F_ret`，再与本地跨模态表征 `F_local` 做特征级门控融合。

#### T4.3 实现残差 RA-MTR 头与两轮置信度渐进重检索调度器
* **具体参考**：
  * 基础重建头结构参考 `siyi-wind/TIP` 公式 (2) 的分类/回归双分支线性头；
  * 迭代去掩码调度参考 `alps-lab/remasker` 的渐进掩码思想。
* **实现细节**：
  1. **残差预测**：利用精排注意力权重或 Softmax 相似度对 Top-K 邻居在目标列上的真实值加权，算出基础锚点 `x_anchor`；`ra_mtr_head.py` 对连续列输出基于锚点的残差均值 `Δx` 与对数方差 `log(σ^2)`，对类别列输出 Logits 修正。
  2. **两轮渐进调度（`iterative_refiner.py`）**：
     * **第 1 轮**：输入原始掩码 `M_q`，预测所有缺失列及不确定性（连续列看预测方差，类别列看预测熵）；
     * **特征回填与解冻**：按不确定性从小到大排序，选取最自信的 Top-50% 缺失列填入第 1 轮预测值，并将它们在 `M_q` 中标记为“已观测（0）”；
     * **第 2 轮**：带着更新后的更完整表格重新走一遍“观测交集精排 + 差异校准 + 三维交互”，输出最终全列插补结果（训练时可对两轮均计算 `L_ra-mtr` 损失，以 0.5 + 1.0 加权）。

#### T4.4 *(高阶冲顶会可选)* 接入条件混合流匹配/扩散解码头
* **具体参考**：`MinkaiXu/TabDiff`（`tabdiff/` 下的连续时间混合扩散与 `sample_impute`）与 `hengruizhang98/DiffPuter`（条件去噪插补）。
* **实现细节**：将 `F_final` 作为 Cross-Attention / AdaLN 条件，替换 `ra_mtr_head.py`，实现连续高斯流匹配 + 类别离散掩码扩散的联合采样，支持多重插补与更高的分布保真度（Wasserstein Distance）。

---

### Phase 5：SOTA 横向对比、消融矩阵与论文可视化

#### T5.1 用 `uv` 隔离环境跑齐 2024–2026 插补与多模态 SOTA 基线
* **具体参考与执行方式**：
  * **经典基线**：直接用 `hyperimpute` 包跑 Mean/Mode、MissForest、HyperImpute（可单独 `uv venv .venv_baselines` 隔离旧版依赖）；
  * **纯表格 SOTA**：分别在隔离环境中调用 `alps-lab/remasker`、`hengruizhang98/DiffPuter` 和 `MinkaiXu/TabDiff` 官方代码，读取 Phase 1 锁定的统一 `.pt` 掩码，导出预测插补矩阵 `.pt`；
  * **多模态基线**：跑 `siyi-wind/TIP`（原版）与 `siyi-wind/DyMo`（参考其 `datasets/IMI_imputed_data/` 评测下游分类，验证 PRISM 插补数据能否直接打破 DyMo 中的插补噪声困境）；
  * 统一由主环境 `scripts/05_eval_baselines.py` 读取各基线导出的 `.pt` 插补结果，确保指标口径 100% 公平一致。

#### T5.2 跑全核心消融矩阵与敏感性分析
* **具体执行**：编写 `scripts/06_run_ablations.sh`，依次切换 Hydra 配置开关跑完消融矩阵：
  1. `retrieval.enabled=false`（退化为纯参数化 TIP + PLE）；
  2. `retrieval.use_image=false`（**关键反驳实验**：纯“表补表”检索，证实在高缺失率下崩溃）；
  3. `fusion.use_delta=false, head.use_ra_mtr=false`（退化为 Naive Image-kNN）；
  4. `loss.asym_tab_weight=0` 与 `loss.nca_itm_weight=0`（逐一验证双空间解耦与 ModernNCA 软匹配增益）；
  5. `head.iter_steps=1` vs `head.iter_steps=2`；
  6. 超参敏感性扫描：邻居数 `K ∈ {1, 3, 5, 10, 20}`。

#### T5.3 生成论文定性 Case Study 可视化图
* **具体参考**：`siyi-wind/TIP` 中的 Grad-CAM 跨模态注意力可视化代码（原论文 Fig. 12 & Fig. 13 风格）。
* **实现细节**：在 `src/prism/utils/visualization.py` 中用 `matplotlib` 编写本地出图脚本：
  * 从 DVM（特别是类似原论文 Fig. 13 中的车内视角、局部拍摄角度、外观相近车型）和医疗数据中挑选典型样本；
  * 一图同时绘制：**[残缺 Query 图表] $\to$ [精排 Top-3 邻居图像+关键表格字段] $\to$ [视觉差异热力图] $\to$ [沿用邻居 vs. 图像现场改写字段对比表]**，直接输出高分辨率矢量 PDF 用于论文排版。