# GBM spatial boundary

从配准的 H&E 图像和 Visium HD 原始 2 µm 格点出发，生成核关联表达矩阵，再用带标签的单核参考做细胞注释。已准备好表达矩阵的用户可以从第 3 步开始。

| 步骤 | 程序 | 输入和输出 |
| --- | --- | --- |
| 1. 核分割 | [segmentation.py](scripts/segmentation.py) | 全分辨率 RGB TIFF → 核轮廓、置信度和核编号 |
| 2. RNA 归属及质控 | [counts.py](scripts/counts.py) | 核轮廓、原始计数、组织掩膜和格点坐标 → 细胞 × 基因稀疏矩阵 |
| 3. 细胞注释 | [annotation.py](scripts/annotation.py) 和 [annotation_rules.py](scripts/annotation_rules.py) | 用自备参考训练三级分类器，输出标签、分差和建议报告层级 |
| 4. 髓系亚群复核 | [myeloid.py](scripts/myeloid.py) | 固定大类，为 Myeloid 细胞计算 12 类预测和整位供者留出结果 |

这里发布的是 HD40 U2 和 My12c 的可移植实现。仓库不提供患者数据、单核参考矩阵、院内模型、病理图像或历史校准表。新训练的分类器及平台偏移会随输入改变。使用者需要独立评估结果，不能据此逐细胞复现院内标签。核轮廓不代表细胞膜，`Malignant` 表示由表达注释得到的 malignant cell，不能单独确证恶性克隆。

## 先用合成数据检查安装

在仓库根目录运行以下命令。两套 Python 3.11 环境通过文件交换结果，避免旧版 PyTorch 和新版 NumPy 的兼容问题。测试在临时目录生成输入，不需要样本或权重。

```bash
python3.11 -m venv .venv/seg
.venv/seg/bin/python -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cpu
.venv/seg/bin/python -m pip install -r requirements-segmentation.txt
.venv/seg/bin/python -m unittest discover -s tests -p 'test_segmentation.py' -v

python3.11 -m venv .venv/rna
.venv/rna/bin/python -m pip install -r requirements-annotation.txt
.venv/rna/bin/python -m unittest discover -s tests -p 'test_[acm]*.py' -v
```

## 1. 分割每个采集区的核

从 [StarDist 官方模型包](https://github.com/stardist/stardist-models/releases/download/v0.1/python_2D_versatile_he.zip) 取出 `weights_best.h5`，放到本地 `inputs/`。程序核对权重 SHA-256，用 PyTorch 在 CPU 上推理。每个采集区单独运行一次，指定不同的输出路径。

```bash
.venv/seg/bin/python scripts/segmentation.py --image inputs/he.tif \
  --weights inputs/weights_best.h5 --output outputs/nuclei.npz
```

使用原始方向的三通道 uint8 图像。整幅图像合并 RGB 计算 P5–P90，线性缩放且不截断。按 1024 px 核心区和 128 px 外延分块，在得分大于 0.10 的候选上做块内和跨块非极大值抑制（NMS 0.30）。按全局候选位置编号后严格保留得分大于 0.40 的核。输出 `xy` 为每核 32 个顶点的原图 (x, y) 像素坐标，`point` 为检测锚点，`prob` 为得分，`nucleus_id` 从 1 开始且可跳号。

## 2. 构建原始表达矩阵

准备两个带表头的制表符分隔文件。下例是虚构的文件名和尺寸。实际使用时从配准记录获取像素标定、边框和图像坐标。所有路径相对于 `captures.tsv` 所在目录。

`inputs/captures.tsv` 每个采集区一行。

```tsv
capture	um_per_pixel	nuclei	matrix	feature_slice	positions	frames
demo	0.5	../outputs/nuclei.npz	square_002um_raw_feature_bc_matrix.h5	feature_slice.h5	square_002um_tissue_positions.parquet	frames.tsv
```

每个采集区的 `frames.tsv` 每条带一行，左、上边界包含在内，右、下边界不包含在内。多条带来自同一人时使用相同的去标识化 `patient_id`。只分析整幅图时写一个覆盖全图的框即可。

```tsv
strip	patient_id	left	top	right	bottom
field-a	donor-a	0	0	22000	22000
```

```bash
.venv/rna/bin/python scripts/counts.py --captures inputs/captures.tsv --output outputs/query
```

程序要求原始矩阵包含按行排列的完整方形 2 µm 网格，条码形如 `s_002um_00000_00000-1`。核对位置表的条码、阵列行列和全分辨率坐标，读取 `feature_slice.h5` 中的 `masks/filtered`。格点中心到核多边形的距离必须严格小于 2 µm，且仅有一个候选核。先在全幅分配，再按核质心筛框。质控保留 UMI ≥ 50、检出基因 ≥ 30、MT- 基因 UMI 占比 ≤ 20% 的细胞。

`outputs/query/` 包含原始整数 CSR 矩阵 `counts.npz`、与行对应的 `cells.tsv` 和与列对应的 `genes.tsv`。按 `cell_uid` 合并注释。`nucleus_x_px/y_px` 是图像坐标，`centroid_x_um/y_um` 是归属格点在各自采集区内的平均位置。各采集区分别定位。大型采集区需要足够内存容纳单区完整稀疏矩阵及汇总结果。

## 3. 训练和注释

查询和参考目录使用相同的三个文件。每个细胞有唯一的 `cell_uid`，每个基因有唯一的 `gene_id` 和对应的 `gene_symbol`。参考的基因表指定面板及顺序，查询可以有额外基因。准备已完成抽样的训练参考，移除留出核。参考 `cells.tsv` 还需以下列。

| 字段 | 约定 |
| --- | --- |
| `patient_id` | 同一供者使用同一 ID，公共参考和本队列使用互不重复的 ID |
| `house` | 1 为本队列，0 为公共参考 |
| `cell_type`, `gbmspace_coarse`, `cell_subtype` | 大类、中层、亚群，每个子类只能有一个上级 |

```bash
.venv/rna/bin/python scripts/annotation.py --query outputs/query \
  --reference references/joint --output outputs/calls.tsv
```

模型按查询的面板 UMI 深度对单核计数做二项降深，与原深度训练行合并。排除 16 个复核标志基因后，取平方根、逐行 L2 归一化并乘 8。三级分类器按类别、参考来源和供者加权。模型检出基因不足 5 个的细胞标为 `Unclassified`。可在查询表或框表增加 `personal_weight`，每位配对供者用一个独立验证选定的 0–1 权重，默认 0。

**没有独立证据时仍会输出预测，但建议报告层级为 `review`。** 若有外部复核结果，可在上面的命令中加入以下参数，另选输出文件。

- `--evidence inputs/evidence.tsv` 需要每个查询 `cell_uid` 恰好一行。提供两套独立预测 `v29_cell_type`、`v29_cell_subtype`、`space_cell_type`、`space_cell_subtype` 及 `primary_lt_half_raw` 标志（主计数小于原始计数的一半时为 1，直接使用原始计数时为 0）。若要启用改标规则，再提供 `cnv_status` 和 [FLAGS](scripts/annotation_rules.py) 中全部布尔字段。染色体臂证据、配对分类器结果和 H&E 血管掩膜判据由使用者提供。缺少测量时请省略该组，不要用全零代替。
- `--checks inputs/checks.tsv` 配合上面的证据表使用。每个 `level,label` 一行，`level` 用三级标签的字段名。填写降深留出验证的 `n_in,donors_in,f1_in,n_space,donors_space,f1_space`。每个来源的判据为至少 50 个核、3 位供者及 F1 ≥ 0.5。

`mal_score` 是改标前模型对恶性细胞类别的打分，缺少可比较的类别时留空。`recommended_resolution` 分为 `review`、`broad` 和 `subtype`。查看通过亚群复核的结果时用 `reportable_subtype`。未达到报告标准的预测仍保留，避免把证据不足的细胞从组成分母中直接删去。

## 4. 可选的 My12c 髓系复核

```bash
.venv/rna/bin/python scripts/myeloid.py --query outputs/query --calls outputs/calls.tsv \
  --reference references/myeloid --output outputs/final.tsv
```

用同一模型面板及两个来源的原始单核参考，`Myeloid` 需覆盖 12 个亚群，包括 `Ambiguous (TAMs)`。整位供者留出后训练集仍需覆盖 12 类。平台校正需要至少两位 HD 供者和两位本队列单核供者有可用均值，每人每平台至少 50 个髓系细胞，HD 端还要求每个细胞检出 ≥ 25 个模型基因。

默认从当前输入估计 HD 和单核平台均值之差。若使用冻结校准值，添加 `--calibration inputs/means.tsv`，每个平台和供者一行，含 `platform`（HD 或 snRNA）、`patient_id`、`n` 和以模型基因 ID 命名的变换后均值列。先合并同一人的所有条带，再对供者等权平均。

`my12_shift` 为校正后主标签，`my12_raw` 是未校正对照。只更新髓系亚群。具名亚群进入 `reportable_subtype` 需要大类有支持、分差 ≥ 0.10、至少 25 个模型基因、校正前后及留出预测同名，并通过两个来源的降深验证。参考中的模糊类别单列。

---

早期[公开数据检索记录](NOTES_VisiumHD_GBM_public_data.md)和 `sources/` 仅供历史查阅。以上程序均可直接从本仓库运行，无需本地子模块。
