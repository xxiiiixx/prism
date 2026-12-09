# PRISM：基于原型检索与图像校准的自监督多模态缺失值插补框架设计文档

> **推荐模型名称**：**PRISM**（**P**rototype-**R**etrieval and **I**mage-calibrated **S**elf-supervised **M**ultimodal Imputer）
> * **命名寓意**：如同一束白光穿过三棱镜（Prism）被分解为不同光谱，PRISM 将图像-表格多模态特征空间解耦为**“图文共有光谱（视觉语义）”**与**“表格特有光谱（非视觉结构）”**，再结合视觉差异校准完成高精度折射重建；同时可直接作为 `TIP`（ECCV 2024）在数据插补方向上的直接演进继承者（别名：`RA-TIP`）。

---

## 第一章：PRISM 是什么（项目定位与问题定义）

### 1.1 核心定位
**PRISM** 是一个面向**不完整多模态数据（配对图像 + 含缺失异质表格）**的两阶段检索增强自监督数据插补框架。它旨在解决传统纯表格插补缺乏视觉先验、以及原版 **TIP（ECCV 2024）** 在缺失值重建上存在的三大结构性缺陷（缺失特征间互盲、单步点估计均值回归、对比空间视觉偏见与硬负样本近邻撕裂），从而生成高保真、分布一致且具备样本级可解释性的混合型（连续 + 类别）表格插补结果，并直接缓解 TIP 作者后续工作 **DyMo（ICLR 2026）** 所指出的“丢弃还是插补的两难困境（discarding-imputation dilemma）”。

### 1.2 形式化问题定义
给定一个完整的历史多模态参考库（Support Set）：

$$\mathcal{D}_{\text{ref}} = \{(\boldsymbol{X}_k^i, \boldsymbol{X}_k^t)\}_{k=1}^{M}$$

其中图像样本与表格向量的维度与属性构成为：

$$\boldsymbol{X}_k^i \in \mathbb{R}^{H \times W \times 3}, \qquad \boldsymbol{X}_k^t = [x_{k,1}^t, \dots, x_{k,N}^t]$$

表格包含 `N_a` 个类别特征和 `N - N_a` 个连续特征。在推理或插补阶段，输入一个带有未知缺失的查询样本（Query）：

$$q = (\boldsymbol{X}_q^i, \tilde{\boldsymbol{X}}_q^t, \boldsymbol{M}_q)$$

其中 `M_q` 为二值缺失掩码（1 表示缺失，0 表示已观测），残缺表格仅保留非缺失位置集合 `O_q` 的真实观测值。PRISM 的目标是结合**当前样本视觉与表格线索**以及**从库中检索并经视觉校准的 Top-K 个近邻原型**，精准重建出所有缺失位置集合 `U_q` 的数值或概率分布：

$$\hat{\boldsymbol{X}}_{q, \mathcal{U}_q}^t = \mathcal{F}_{\text{PRISM}}\Big(\boldsymbol{X}_q^i, \tilde{\boldsymbol{X}}_q^t, \boldsymbol{M}_q \,\Big|\, \{(\boldsymbol{X}_k^i, \boldsymbol{X}_k^t)\}_{k \in \text{Top-}K(q)}\Big)$$

### 1.3 两阶段工作范式
* **Stage 1（非对称检索底座预训练）**：不训练参数化重建头，仅通过**非对称双空间对比学习**与 **ModernNCA 式软邻域匹配**，训练出在高达 85% 缺失率下依然不会发生空间偏移的跨模态检索器，并将参考库编码存入离线向量索引。
* **Stage 2（检索增强与视觉校准重建）**：冻结检索索引，通过“粗排 + 观测交集精排”召回 Top-K 邻居，显式计算**视觉差异 `ΔI` 与表格差异 `ΔT`** 对邻居锚点进行校准，经由**三维门控交互层**与**两轮渐进式残差 RA-MTR** 输出最终插补值。

---

## 第二章：系统架构图（Mermaid）

以下使用 Mermaid 绘制 PRISM 的完整两阶段架构与数据流图（Stage 1 负责“找得准”，Stage 2 负责“校得准、补得精”）：

```mermaid
flowchart TB
    subgraph S1["Stage 1: 双空间非对称检索底座预训练 (无参数化MTR头)"]
        direction LR
        Q_in["残缺 Query 视图: 强增强图像 + 动态混合掩码表格 (ρ 取值 0.15~0.85)"]
        K_in["完整 Key 视图: 干净图像 + 完整表格"]

        Q_in --> Q_enc["在线编码器 θ: 图像编码器 / 表格编码器"]
        K_in --> K_enc["EMA 动量编码器 θ_ema (Stop-Grad 稳定锚点)"]

        Q_enc --> L1["L_asym-itc: 非对称图文对比 (共享光谱 S_shared)"]
        K_enc --> L1

        Q_enc --> L2["L_asym-tab: 非对称表表对比 (特有光谱 S_spec)"]
        K_enc --> L2

        Q_enc --> L3["L_nca-itm: ModernNCA 软邻域重建损失 (替代硬负样本 ITM)"]
        K_enc --> L3

        K_enc --> IDX[("离线向量库 & 完整样本池")]
    end

    subgraph S2["Stage 2: 检索增强与视觉差异校准插补 (RA-MTR)"]
        direction TB
        Test_Q["输入样本: 图像 X_q + 残缺表格 ~X_q (掩码 M_q)"]

        Test_Q --> Coarse["1. 动态双空间粗排: 观测率加权融合图像分与特有表格分 (向量 Top-50)"]
        IDX --> Coarse
        Coarse --> Fine["2. 观测交集精排: 仅在非缺失列 O_q 算相似度 (屏蔽 MSK 令牌, 选 Top-K)"]

        Fine --> Neighbors["召回 Top-K 完整邻居对: (I_k, T_k)"]
        Test_Q --> Delta["3. 跨模态差异校准模块"]
        Neighbors --> Delta

        Delta --> V_k["构建校准邻居向量 v_k = T_k + MLP(ΔI_qk || ΔT_qk)"]

        Test_Q --> Local["局部跨模态表征 F_local (列间自注意力 + 图像交叉注意力)"]
        V_k --> RetAttn["跨样本检索注意力 F_ret (Retrieval Cross-Attention)"]

        Local --> Gate["4. 特征级自适应门控融合: F_final = σ(g)·F_local + (1-σ(g))·F_ret"]
        RetAttn --> Gate

        Gate --> IterHead["5. 两轮渐进式残差 RA-MTR 解码头 (或条件流匹配头)"]
        Neighbors -.->|"软加权基础锚点 x_anchor"| IterHead
        IterHead -->|"第1轮回填高置信度特征并解除 MSK"| Test_Q
        IterHead --> Output["最终输出: 连续特征(均值/方差) + 类别特征概率分布"]
    end

    S1 ==>|"冻结检索编码器与离线索引"| S2
```

---

## 第三章：详细项目目录树（基于 `uv init`）

项目通过如下命令初始化基础骨架：

```bash
uv init prism --python 3.12
cd prism
uv add torch torchvision pytorch-lightning  rtdl-num-embeddings albumentations hydra-core scikit-learn scipy
```

随后按模块化科研工程规范展开。**下方目录树详细标注了每个核心模块的职责及具体参考的开源仓库。**

### 3.0 数据与产物路径

- 原始数据：`/backup01/caiwang/DVM`（`tables_V2.0/`、`resized_DVM/`、`confirmed_fronts/`）
- 预处理结果：`/backup01/caiwang/prism/data/`
- 每次实验的配置快照、检查点、指标日志：`/backup01/caiwang/prism/runs/<任务>/<名字>_<时间戳>/`
- 仓库只放代码与配置。

### 3.1 完整目录结构

```text
prism/
├── .python-version                      # [uv init 默认生成] 锁定 Python 版本 (3.12)
├── .gitignore                           # Python 模板；数据与产物在 /backup01/caiwang/prism，不入库
├── pyproject.toml                       # [uv init 默认生成] 声明项目元信息与全部核心依赖
├── uv.lock                              # [uv sync 生成] 精确锁死跨机器复现依赖版本
├── README.md                            # [uv init 默认生成] 项目说明、数据准备与快速启动指令
├── main.py                              # [uv init 默认生成] 统一 CLI 入口 (调度 pretrain / build_index / impute / eval)
│
├── configs/                             # Hydra / YAML 实验配置中心 (参考 siyi-wind/TIP)
│   ├── base.yaml                        # 全局随机种子、GPU 设备、CSVLogger 日志配置
│   ├── stage1.yaml                      # Stage 1 组合入口 (base + dataset/dvm + model/stage1 + smoke)
│   ├── dataset/
│   │   ├── dvm.yaml                     # DVM 汽车数据集配置 (17列: 4类别+13连续, entity_id 由 Adv_ID 填充)
│   │   ├── mimic_cxr_iv.yaml            # MIMIC-CXR + MIMIC-IV 公开医疗多模态配置
│   │   └── ukbb.yaml                    # UK Biobank 心脏MRI + 75列临床特征配置
│   ├── model/
│   │   ├── stage1_retriever.yaml        # Stage 1 编码器、EMA动量、PLE编码维度、三项损失权重配置
│   │   ├── stage1.yaml                  # 当前 Stage 1 实际配置 (d_model/PLR/tau/lr/warmup/queue)
│   │   └── stage2_imputer.yaml          # Stage 2 Top-K、差异MLP、门控维度、两轮渐进阈值配置
│   └── missingness/
│       └── benchmark_masks.yaml         # MCAR / MAR / MNAR / RFM / MIFM 缺失矩阵生成配置
│
├── src/
│   └── prism/
│       ├── __init__.py
│       ├── main.py                      # python -m prism.main
│       ├── cli/                         # 统一命令行入口
│       │   ├── __init__.py
│       │   └── main.py                  # prism prepare / masks / eval / train-stage1
│       │
│       ├── data/                        # 数据加载与动态/真实缺失机制模块
│       │   ├── __init__.py
│       │   ├── datasets.py              # 图文配对数据集封装 (统一 entity_id: DVM=Adv_ID) [参考: siyi-wind/TIP]
│       │   ├── augmentations.py         # 图像强/弱增强(Cutout/Crop)与表格变换 [参考: siyi-wind/TIP]
│       │   ├── masking.py               # 混合缺失生成器: MCAR/MAR/MNAR/RFM/MIFM + Re-masking [参考: alps-lab/remasker & hengruizhang98/DiffPuter]
│       │   └── transforms.py            # 类别编码、连续数值预处理 [参考: yandex-research/rtdl & LAMDA-Tabular/TALENT]
│       │
│       ├── models/
│       │   ├── __init__.py
│       │   ├── backbones/               # 底层编码骨干网络
│       │   │   ├── image_encoder.py     # ResNet-50 / ViT 视觉空间特征提取与序列投影 [参考: siyi-wind/TIP]
│       │   │   ├── num_embeddings.py    # 连续特征精细编码(PLE / Periodic Embeddings), 替代共享线性层 [参考: yandex-research/rtdl]
│       │   │   ├── tabular_encoder.py   # Transformer 表格编码器 ([MSK]/[CLS]/列名嵌入/非缺失自注意力掩码) [参考: siyi-wind/TIP]
│       │   │   └── ema_wrapper.py       # 动量教师编码器 (EMA Momentum Update + Stop-Grad) [参考: siyi-wind/TIP]
│       │   │
│       │   ├── retrieval/               # 非对称跨模态检索系统 (核心模块一)
│       │   │   ├── index_manager.py     # 离线向量建库、GPU加速粗排、按 entity_id 屏蔽自身逻辑 [参考: yandex-research/tabular-dl-tabr]
│       │   │   ├── coarse_reranker.py   # 动态观测率加权粗排 + 观测列交集精排打分器 [原创核心模块]
│       │   │   └── memory_queue.py      # 跨Batch负样本队列 / ModernNCA 随机邻域采样器(SNS) [参考: LAMDA-Tabular/TALENT]
│       │   │   ├── cache_builder.py     # 离线编码训练集 + 屏蔽 entity 的 Top-K 候选
│       │   │
│       │   ├── fusion/                  # 视觉校准与三维交互模块 (核心模块二)
│       │   │   ├── delta_calibration.py # 视觉差异 ΔI 与已知表格差异 ΔT 残差校准器 [参考: yandex-research/tabular-dl-tabr 的 ValueModule]
│       │   │   ├── interaction_3d.py    # 列间Self-Attn + 图像Cross-Attn + 检索邻居Retrieval-Attn [参考: siyi-wind/TIP & tabular-dl-tabr]
│       │   │   └── modality_gate.py     # 共有/特有特征级自适应门控融合 (长尾样本退化保护) [参考: siyi-wind/STiL 的解耦思想]
│       │   │
│       │   ├── heads/                   # 重建与预测头 (核心模块三)
│       │   │   ├── ra_mtr_head.py       # 残差混合重建头 (输出连续值 μ/σ² 与类别 Logits) [参考: siyi-wind/TIP]
│       │   │   ├── iterative_refiner.py # 两轮置信度渐进式去掩码与重检索调度器 [参考: alps-lab/remasker]
│       │   │   └── flow_head.py         # [高阶可选] 条件混合流匹配/扩散解码头 [参考: MinkaiXu/TabDiff & hengruizhang98/DiffPuter]
│       │   │
│       │   ├── stage1_module.py         # PyTorch Lightning Stage 1 训练封装 (检索底座预训练)
│       │   └── stage2_module.py         # PyTorch Lightning Stage 2 训练封装 (RA-MTR 插补微调)
│       │
│       ├── losses/                      # 损失函数库
│       │   ├── __init__.py
│       │   ├── asym_contrastive.py      # L_asym-itc (共享空间) 与 L_asym-tab (特有空间) 非对称 InfoNCE [原创 + siyi-wind/TIP]
│       │   ├── soft_nca_itm.py          # L_nca-itm: ModernNCA 软邻域重建匹配损失 [参考: LAMDA-Tabular/TALENT]
│       │   └── imputation_loss.py       # 混合类型插补损失 (Huber/高斯NLL + 类别CE + 残差正则) [参考: MinkaiXu/TabDiff]
│       │
│       ├── evaluation/                  # 完备插补与下游效用评测套件
│       │   ├── __init__.py
│       │   ├── point_metrics.py         # 连续 RMSE/MAE + 类别 Accuracy/Macro-F1 [参考: hengruizhang98/DiffPuter]
│       │   ├── distribution_metrics.py  # Wasserstein Distance (WD) / 相关性矩阵恢复误差 [参考: MinkaiXu/TabDiff]
│       │   ├── utility_eval.py          # Imputation Utility (插补后喂给 XGBoost / DyMo 的下游分类 AUC) [参考: alps-lab/remasker & siyi-wind/DyMo]
│       │   └── retrieval_metrics.py     # 缺失状态下的检索 Recall@K 与精排质量评估 [原创]
│       │
│       └── utils/
│           ├── visualization.py         # Grad-CAM 跨模态定位、Top-K 检索病例/汽车可视化绘图 [参考: siyi-wind/TIP]
│           └── misc.py                  # 随机种子、分布式工具与日志格式化
│
├── scripts/                             # 一键复现与消融脚本
│   ├── 01_prepare_masks.py              # 预生成可复现的 MCAR/MAR/MNAR/MIFM 基准测试集掩码
│   ├── 01_prepare_dvm.py                # DVM 预处理 (一图一表、物理列、40/10/50 划分)
│   ├── 02_train_stage1.sh               # 启动 Stage 1 非对称检索预训练
│   ├── 02_eval_imputation.py            # 固定掩码下的插补评测 (perfect/mean 基线)
│   ├── 03_train_stage1.py               # Stage 1 训练 (Hydra + runs/)
│   ├── 03_build_cache.py          # 离线编码 Support Set 并预缓存 Top-50 候选索引
│   ├── 04_train_stage2.sh               # 启动 Stage 2 视觉差异校准 RA-MTR 训练
│   ├── 05_eval_baselines.py             # 统一评测脚本 (对比 ReMasker, DiffPuter, TabDiff, TIP, DyMo)
│   └── 06_run_ablations.sh              # 一键运行诊断实验与核心消融矩阵
│
└── tests/                               # 单元测试 (确保无泄露、无维度错位)
    ├── test_leakage_mask.py             # 测试训练检索时是否正确按 subject_id 屏蔽自身
    ├── test_dvm_dataset.py              # DVM 数据集 (两视图/固定掩码/entity 哈希)
    ├── test_evaluation.py               # 评测指标 (点精度/分布/下游效用)
    ├── test_masking.py                  # 五种缺失机制与边界
    ├── test_num_embeddings.py           # PLR/PLE 数值嵌入
    ├── test_stage1.py                   # Stage 1 前向/EMA/优化器
    ├── test_rerank_no_msk.py            # 测试精排阶段是否严格屏蔽了 [MSK] 位置
    └── test_shapes_and_grads.py         # 测试两阶段梯度流动与 EMA 冻结状态
```

### 3.2 核心模块与参考开源仓库映射表

| PRISM 核心模块 | 对应文件 | 主要参考论文与官方开源仓库 | 具体借鉴的设计要点 |
| :--- | :--- | :--- | :--- |
| **多模态骨干与基础预处理** | `image_encoder.py`<br>`tabular_encoder.py`<br>`datasets.py` | **TIP (ECCV 2024)**<br>`https://github.com/siyi-wind/TIP` | 图像序列映射、`[MSK]`/`[CLS]` 令牌化、非缺失自注意力掩码、列名嵌入、DVM/UKBB 数据清洗流。 |
| **连续数值精细编码** | `num_embeddings.py` | **RTDL (NeurIPS 2022)**<br>`https://github.com/yandex-research/rtdl` | 用分段线性编码（PLE）或周期性嵌入（PLR）取代 TIP 原版粗糙的“单层共享线性投影”，提升连续数值回归精度。 |
| **样本检索索引与差异 Value 编码** | `index_manager.py`<br>`delta_calibration.py` | **TabR (ICLR 2024)**<br>`https://github.com/yandex-research/tabular-dl-tabr` | GPU `torch.topk` 近邻检索、屏蔽自身的批内/全库检索掩码、以及计算特征差异向量后修正邻居 Value 的注意力机制。 |
| **软邻域匹配与 SNS 采样** | `memory_queue.py`<br>`soft_nca_itm.py` | **ModernNCA (ICLR 2025)**<br>`https://github.com/LAMDA-Tabular/TALENT` | 随机邻域采样（SNS）、基于嵌入欧氏距离的 Softmax 软近邻选择概率及其端到端加权目标监督。 |
| **共享/特有特征门控解耦** | `modality_gate.py` | **STiL (CVPR 2025)**<br>`https://github.com/siyi-wind/STiL` | 分离“图文共有”与“模态特有”表征的门控设计思想，防止图像强行干扰非视觉列插补。 |
| **缺失机制与 Re-masking 迭代** | `masking.py`<br>`iterative_refiner.py` | **ReMasker (ICLR 2024)**<br>`https://github.com/alps-lab/remasker` | 当训练参考库本身含原生缺失时的双层掩码（Re-masking）逻辑，以及 MCAR/MAR/MNAR 掩码生成规范。 |
| **混合型分布评测与可选生成头** | `flow_head.py`<br>`point_metrics.py`<br>`distribution_metrics.py` | **DiffPuter (ICLR 2025)** `https://github.com/hengruizhang98/DiffPuter`<br>**TabDiff (ICLR 2025)** `https://github.com/MinkaiXu/TabDiff` | 连续+类别混合型插补统一评估（RMSE/F1/Wasserstein 距离），以及高阶流匹配/扩散解码与 EM 迭代库更新。 |
| **下游分类效用与两难验证** | `utility_eval.py` | **DyMo (ICLR 2026)**<br>`https://github.com/siyi-wind/DyMo` | 验证 PRISM 高保真插补数据喂给下游分类器后，对比 DyMo 动态模态丢弃策略的最终性能收益。 |

---

## 第四章：核心创新点与数学建模

PRISM 围绕**“多模态预训练模型如何从分类表征走向高保真插补”**这一核心命题，针对性解决原版 TIP 的 4 个底层缺陷：

### 创新点 1：共有-特有双空间非对称对比预训练（破解 ITC 的视觉偏见与缺失偏移）
* **原版局限**：原版 ITC 仅最大化图像与表格的互信息，属于**共有特征瓶颈**——它会自动丢弃图像看不见的表格特有特征（如价格、里程、糖尿病史）；同时对称的 30% 换值增强导致高缺失率下检索表征严重偏移。
* **PRISM 方案**：Query 端采用动态混合掩码（掩码率在 0.15 至 0.85 间均匀采样）与强图像增广（防视觉作弊），Key 端走 EMA 动量锚点（防流形坍塌），联合优化**共有空间**与**特有空间**：

$$\mathcal{L}_{\text{asym-itc}} = -\frac{1}{2B}\sum_{j=1}^{B}\left[\log \frac{\exp(\boldsymbol{q}_j^i \cdot \boldsymbol{k}_j^t / \tau)}{\sum_{l=1}^{B}\exp(\boldsymbol{q}_j^i \cdot \boldsymbol{k}_l^t / \tau)} + \log \frac{\exp(\boldsymbol{q}_j^t \cdot \boldsymbol{k}_j^i / \tau)}{\sum_{l=1}^{B}\exp(\boldsymbol{q}_j^t \cdot \boldsymbol{k}_l^i / \tau)}\right]$$

$$\mathcal{L}_{\text{asym-tab}} = -\frac{1}{B}\sum_{j=1}^{B} \log \frac{\exp(\boldsymbol{q}_{j,\text{spec}}^t \cdot \boldsymbol{k}_{j,\text{spec}}^t / \tau)}{\sum_{l=1}^{B}\exp(\boldsymbol{q}_{j,\text{spec}}^t \cdot \boldsymbol{k}_{l,\text{spec}}^t / \tau)}$$

### 创新点 2：ModernNCA 软邻域匹配替代硬负样本 ITM（消除近邻撕裂，统一检索与插补目标）
* **原版局限**：原版 ITM 的 `HardNEG` 强行将外观极其相似的同款车辆或相似病例标记为硬负样本 `0`，在特征空间中撕裂了检索最需要的局部近邻结构。
* **PRISM 方案**：引入 **ModernNCA** 的随机邻域采样（SNS）思想，在采样子集中（剔除自身实体）计算残缺联合表征到完整锚点的软近邻概率：

$$\text{sim}_{qk} = \alpha(r_{\text{obs}})\cos(\boldsymbol{q}_{\text{spec}}^t, \boldsymbol{k}_{\text{spec}}^t) + \big(1-\alpha(r_{\text{obs}})\big)\cos(\boldsymbol{q}^i, \boldsymbol{k}^i)$$

$$p_{qk} = \frac{\exp(\text{sim}_{qk} / \tau_{\text{nca}})}{\sum_{l \in \hat{\mathcal{D}} \setminus \{q\}} \exp(\text{sim}_{ql} / \tau_{\text{nca}})}$$

用软近邻加权邻居的真实表格值直接预测 Query 被掩码列，让检索排序直接受插补误差端到端监督：

$$\hat{\boldsymbol{x}}_{q,\text{nca}}^t = \sum_{k \in \hat{\mathcal{D}} \setminus \{q\}} p_{qk} \cdot \boldsymbol{X}_k^t$$

$$\mathcal{L}_{\text{nca-itm}} = \mathcal{L}_{\text{reg}}\big(\hat{\boldsymbol{x}}_{q,\text{nca},\text{con}}^t, \boldsymbol{X}_{q,\text{con}}^t\big) + \mathcal{L}_{\text{ce}}\big(\hat{\boldsymbol{x}}_{q,\text{nca},\text{cat}}^t, \boldsymbol{X}_{q,\text{cat}}^t\big)$$

Stage 1 总损失精简为：

$$\mathcal{L}_{\text{S1}} = \mathcal{L}_{\text{asym-itc}} + \mathcal{L}_{\text{asym-tab}} + \lambda_{\text{nca}} \mathcal{L}_{\text{nca-itm}}$$

### 创新点 3：观测交集精排 + 视觉差异校准（杜绝盲目“用表补表”）
* **粗排与精排分离**：先用观测率动态加权共有图像空间与特有表格空间召回 Top-50 候选，再**仅在 Query 非缺失列集合上**计算局部精确相似度筛选 Top-K，彻底隔绝 `[MSK]` 噪声：

$$\text{Sim}_{\text{coarse}}(q, k) = \alpha(r_{\text{obs}}) \cos(\boldsymbol{q}_{\text{spec}}^t, \boldsymbol{k}_{\text{spec}}^t) + \big(1 - \alpha(r_{\text{obs}})\big) \cos(\boldsymbol{q}^i, \boldsymbol{k}^i)$$

* **视觉差异残差校准**：绝不丢弃检索到的邻居图像，而是用视觉差异与已知表格差异对邻居表格锚点进行现场修正，再经门控三维交互得到最终列特征：

$$\boldsymbol{v}_k = \boldsymbol{T}_k + \text{MLP}\Big(\big[\text{Proj}(\boldsymbol{I}_q - \boldsymbol{I}_k) \,\|\, \boldsymbol{M}_q^{\text{obs}} \odot (\boldsymbol{T}_q - \boldsymbol{T}_k)\big]\Big)$$

$$\boldsymbol{F}_n^{\text{final}} = \sigma(g_n) \cdot \boldsymbol{F}_n^{\text{local}} + \big(1 - \sigma(g_n)\big) \cdot \boldsymbol{F}_n^{\text{ret}}$$

### 创新点 4：解耦至 Stage 2 的两轮渐进式残差 RA-MTR（打破 `[MSK]` 互盲与均值回归）
* **原版局限**：原版表格编码器限制 `[MSK]` 之间互相不可见，导致多列联合缺失时无法多跳推理，且单步 MSE 严重向均值坍塌。
* **PRISM 方案**：将参数化 MTR 移至 Stage 2，直接预测基于检索软加权锚点的残差修正：

$$\hat{x}_n = \hat{x}_n^{\text{anchor}} + \Delta \hat{x}_n$$

同时采用**两轮置信度渐进重检索**：第 1 轮通过异方差损失同时预测均值与不确定性方差，将不确定性最小的 Top-50% 缺失列回填并解除 `[MSK]` 状态，解锁表格自注意力并触发第 2 轮精排重检索，完成高阶多跳推理与精细重建。对应的 Stage 2 异方差重建损失为：

$$\mathcal{L}_{\text{ra-mtr}} = \sum_{n \in \mathcal{U}_{\text{con}}} \left( \frac{\|\hat{x}_n - x_n\|_2^2}{2\sigma_n^2} + \frac{1}{2}\log \sigma_n^2 \right) + \sum_{n \in \mathcal{U}_{\text{cat}}} \text{CrossEntropy}(\hat{\boldsymbol{p}}_n, y_n)$$

---

## 第五章：实验设计与验证方案

### 5.1 数据集选择（覆盖自然、医疗、高异质多场景）
1. **DVM Car Dataset（自然图像 + 汽车规格表，176,414 对）**：4 个类别特征 + 13 个连续特征。*验证亮点*：既有颜色、车型等强视觉特征，又有上市价格、排量、里程等非视觉特征，适合展示同款车检索与视觉差异颜色修正。
2. **MIMIC-CXR + MIMIC-IV（公开大型胸片 + 重症 EHR 临床表）**：天然包含大量临床真实原生缺失（Native Missingness），用来检验模型在非理想“脏参考库”下的实战能力。
3. **UK Biobank (UKBB) 心脏 MR + 临床表（36,167 对，75 列）** 或 **ADNI 阿尔茨海默病（脑部 MRI + 认知量表）**：验证高维临床特征与医学影像间的协同插补，以及病例检索可解释性。

### 5.2 缺失机制与场景设置
在测试阶段系统构建 5 种严格缺失测试，缺失率横跨 0.1 至 0.9：
* **MCAR / RVM**：完全随机单元格缺失。
* **MAR**：根据已观测列（如年龄、车型年份）条件概率触发缺失。
* **MNAR（信息性非随机缺失）**：依据特征自身数值（如极高价格、极端危重指标）触发缺失。
* **RFM（随机整列特征缺失）** & **MIFM（随机森林 Top-K 最重要特征优先整列缺失）**。

### 5.3 全面评价指标体系
彻底弥补 TIP 原论文的评测漏洞，构建四维评估矩阵：
1. **点估计精度**：连续特征 **RMSE / MAE**（标准化尺度及反标准化真实物理尺度）；类别特征 **Accuracy / Macro-F1**。
2. **联合分布保真度**：插补后数据与真实完整数据的 **Wasserstein Distance (WD)** 与 **特征相关性矩阵 Frobenius 误差**。
3. **插补下游效用（Imputation Utility）**：将各方法插补后的表格送入固定下游模型（XGBoost 及多模态分类器），对比 **分类准确率 / AUC**，并与 **DyMo** 对比验证是否消除了“插补噪声两难困境”。
4. **检索质量与不确定性校准**：缺失状态下检索器的 **Recall@K**，以及两轮渐进预测不确定性方差与真实误差的相关性。

### 5.4 对比基线（全面对齐 2024–2026 SOTA）
* **经典统计学/传统插补**：Mean/Mode、MissForest、HyperImpute (ICML 2022)
* **纯表格深度插补 SOTA**：**ReMasker** (ICLR 2024)、**DiffPuter** (ICLR 2025 Spotlight)、**TabDiff** (ICLR 2025)、**MIRI** (NeurIPS 2025)
* **多模态基线与自建强基线**：**TIP** (ECCV 2024 原版)、**DyMo** (ICLR 2026，测试下游分类与模态恢复表现)、**TabPFN/TabR + ResNet** 组合基线。

### 5.5 诊断性实验与核心消融矩阵

#### A. 动机诊断实验（写进论文第 1/3 章，用数据支撑立论）
1. **ITC 视觉偏见验证**：对比原版 ITC 与 `L_asym-tab` 分别在“视觉可见列（Color）”和“视觉不可见列（Entry_prize）”上的 Recall@5，实证原版 ITC 丢弃非视觉特有特征。
2. **`HardNEG` 近邻撕裂验证**：计算同一车型或同一病症样本在嵌入空间中的平均余弦距离，实证原版 ITM 会将同类邻居强行推远，而 `L_nca-itm` 能将其聚拢。

#### B. 核心消融消去表（Ablation Matrix）

| 消融变体 | 测试目的与预期结论 |
| :--- | :--- |
| **w/o 检索（退化为纯参数化 TIP + PLE）** | 验证引入跨样本记忆锚点在整体及高缺失率下的核心增益。 |
| **Pure Table-to-Table Retrieval（去掉图像 Query 与视觉差异校准）** | **关键反驳实验**：证明高缺失率（50%及以上）或 MIFM 下纯“表补表”崩溃，凸显图像检索钥匙的不可替代性。 |
| **Naive Image-kNN（搜出邻居直接加权平均，无差异校准与 RA-MTR）** | 验证视觉差异校准与残差 RA-MTR 在外观差异样本（如红车 vs 白车）上的修正能力。 |
| **w/o `L_asym-tab` / w/o `L_nca-itm`** | 分别验证双空间解耦与 ModernNCA 软匹配对检索召回与插补精度的独立贡献。 |
| **1-Step RA-MTR vs. 2-Step Iterative RA-MTR** | 验证两轮渐进式解除 `[MSK]` 与重检索在 MIFM / 高缺失场景下的多跳推理增益。 |
| **敏感性分析**：邻居数 K 取值 {1, 3, 5, 10, 20} 与预训练掩码区间 | 确定最优超参区间与推理耗时/精度帕累托前沿。 |

### 5.6 论文定性可视化（Case Study）
绘制 **“残缺样本检索与差异校准图谱”**：展示测试样本的图像（包括 TIP Fig. 13 中的局部拍摄/车内视角困难样本）与残缺表格、系统精排召回的 Top-3 邻居图像与表格锚点，并用热力图与数值对比直观呈现**“哪些字段沿用了邻居，哪些字段由图像差异现场改写”**，突出 PRISM 在医疗与工业场景下的高可解释性。