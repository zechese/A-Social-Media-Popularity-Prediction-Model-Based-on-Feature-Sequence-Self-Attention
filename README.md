# YouTube 视频热度预测项目说明

## 1. 项目目标

本项目用于预测 YouTube 视频未来热度。模型输入包括文本信息、封面图像信息和统计数值信息，输出为处理后的热度标签 `label`。

当前项目包含三类实验：

1. 主模型训练：端到端多模态深度学习模型。
2. 实验 1：基于冻结多模态拼接特征的传统回归模型对比实验。
3. 实验 2：冻结 BERT / ResNet18 特征后的多模态消融实验。

当前 CSV 中的 `label` 已经是处理后的标签，后续实验不再对 `label` 做二次对数变换。

## 2. 数据划分

数据划分脚本为：

```text
data/split_data.py
```

默认划分比例为：

```text
train : val : test = 0.7 : 0.15 : 0.15
```

划分随机种子为：

```text
seed = 42
```

所有实验统一使用同一套数据划分：

```text
data/csv/train.csv
data/csv/val.csv
data/csv/test.csv
```

## 3. 运行环境

建议使用当前项目解释器：

```powershell
python
```

下文命令均默认在项目根目录运行：

```powershell
cd <PROJECT_ROOT>
```

## 4. 主模型

主模型定义在：

```text
model/full_model.py
```

结构为：

```text
文本字段 -> TextEncoder  -> text feature
封面图像 -> ImageEncoder -> image feature
数值特征 -> NumEncoder   -> num feature

text / image / num feature
        ↓
Attention Fusion
        ↓
Predictor
        ↓
main_pred
```

主模型训练：

```powershell
python train\train.py
```

主模型测试：

```powershell
python train\eval.py
```

## 5. 实验 1：传统回归模型对比实验

实验 1 的目标是：在相同的冻结多模态拼接特征上，对比多种传统回归模型，并与本文模型结果放在同一张表中比较。

传统模型统一使用以下拼接特征：

```text
X = 数值特征 + BERT 文本特征 + ResNet18 图像特征
```

特征维度为：

```text
6 + 768 + 512 = 1286
```

默认对比模型包括：

```text
Ridge Regression
Extra Trees Regression
XGBoost Regression
LightGBM Regression
CatBoost Regression
ProposedModel
```

其中 XGBoost、CatBoost 会在检测到 GPU 可用时尽量使用 GPU 训练；LightGBM 使用 OpenCL 后端，在 Windows 环境下不够稳定，因此默认使用 CPU。确认本机 LightGBM GPU 可用时，可以额外添加 `--lightgbm-use-gpu`；脚本会把 Boost.Compute 缓存目录固定到项目内，避免 Windows 用户目录下的缓存路径乱码问题。如果 GPU 版本依赖不可用，可以在训练时添加 `--no-use-gpu` 改回 CPU。

### 5.1 提取冻结特征

如果 `features/` 下已经存在 `train_text.npy`、`train_img.npy`、`train_num.npy` 等文件，可以跳过此步。

```powershell
python experiment_1\extract_features.py --skip-existing
```

### 5.2 训练传统回归模型

训练脚本只使用训练集和验证集，并保存模型参数：

```powershell
python experiment_1\train_regressors.py
```

快速训练部分模型：

```powershell
python experiment_1\train_regressors.py --models ridge catboost
```

强制使用 CPU：

```powershell
python experiment_1\train_regressors.py --no-use-gpu
```

手动尝试 LightGBM GPU：

```powershell
python experiment_1\train_regressors.py --models lightgbm --lightgbm-use-gpu
```

训练阶段输出：

```text
checkpoints/experiment_1/regressor_train_results.json
checkpoints/experiment_1/regressor_models/
```

模型保存格式：

| 模型 | 保存格式 |
|---|---|
| Ridge / Extra Trees / XGBoost / LightGBM | `.joblib` |
| CatBoost | `.cbm` |

### 5.3 测试传统回归模型

测试脚本加载已保存的模型参数，在验证集和测试集上评估，并可合并本文模型结果：

```powershell
python experiment_1\test_regressors.py
```

测试阶段输出：

```text
checkpoints/experiment_1/regressor_comparison.csv
checkpoints/experiment_1/regressor_comparison.json
checkpoints/experiment_1/regressor_outputs/
```

输出指标包括：

```text
val_mae
val_mse
val_rmse
val_r2
test_mae
test_mse
test_rmse
test_r2
train_seconds
model_path
```

### 5.4 Hybrid 补充实验

`hybrid_heads` 脚本用于运行实验 1 的补充对比。当前默认比较三种融合方式，并使用多个随机种子汇总均值和标准差：

```text
no_attention_concat_mlp：模态编码后拼接融合 + MLP
full_attention_mlp：普通注意力加权融合 + MLP
sigmoid_residual_gated_mlp_aux：注意力残差门控融合 + MLP
```

```powershell
python experiment_1\train_hybrid_heads.py
```

默认使用 `--seed 42`。如需多次运行看整体趋势，可使用 `--seeds`：

```powershell
python experiment_1\train_hybrid_heads.py --seeds 42 2024 3407
```

如需手动指定其他 hybrid 模型，可使用 `--hybrid-models`：

```powershell
python experiment_1\train_hybrid_heads.py --hybrid-models no_attention_concat_mlp full_attention_mlp sigmoid_residual_gated_mlp_aux --seeds 42 2024 3407
```

输出路径：

```text
checkpoints/experiment_1/hybrid_heads/hybrid_head_comparison.csv
checkpoints/experiment_1/hybrid_heads/hybrid_head_comparison.json
checkpoints/experiment_1/hybrid_heads/hybrid_head_summary.csv
checkpoints/experiment_1/hybrid_heads/hybrid_head_summary.json
```

## 6. 实验 2：冻结特征消融实验

实验 2 采用两阶段设计：

1. 冻结 BERT 和 ResNet18，离线提取特征。
2. 在固定特征上训练轻量级消融模型。

### 6.1 提取冻结特征

```powershell
python experiment_2\extract_frozen_features.py
```

该脚本会保存：

```text
features/ablation_frozen/train.pt
features/ablation_frozen/val.pt
features/ablation_frozen/test.pt
```

### 6.2 训练消融模型

训练脚本只使用训练集和验证集，并保存每个消融组、每个随机种子的最佳模型参数：

```powershell
python experiment_2\train_ablation.py
```

训练阶段输出：

```text
checkpoints/ablation/ablation_train_results.json
checkpoints/ablation/{ablation_type}_seed_{seed}.pth
```

`.pth` 文件保存内容包括：

```text
model_state_dict
ablation_type
seed
selection_metric
val_metrics
config
```

当前消融组：

```python
ablation_types = [
    "full",
    "no_aux_heads",
    "only_num",
    "no_text",
    "no_image",
    "no_num",
    "no_attention"
]
```

默认训练随机种子：

```python
seeds = [42, 2024, 3407]
```

### 6.3 测试消融模型

测试脚本加载训练阶段保存的 checkpoint，在验证集和测试集上统一评估：

```powershell
python experiment_2\test_ablation.py
```

测试阶段输出：

```text
checkpoints/ablation/ablation_results.json
```

结果分析和画图：

```powershell
python experiment_2\analyze_results.py
```

图表输出：

```text
checkpoints/ablation/ablation_results.png
```

## 7. 推荐运行顺序

完整复现实验时，建议先得到实验 2 的本文模型结果，再运行实验 1 汇总对比表。

### 7.1 主模型

```powershell
python train\train.py
python train\eval.py
```

### 7.2 实验 2

```powershell
python experiment_2\extract_frozen_features.py
python experiment_2\train_ablation.py
python experiment_2\test_ablation.py
python experiment_2\analyze_results.py
```

### 7.3 实验 1

```powershell
python experiment_1\extract_features.py --skip-existing
python experiment_1\train_regressors.py
python experiment_1\test_regressors.py
```

## 8. 注意事项

1. 实验 1 已拆分为 `train_regressors.py` 和 `test_regressors.py`，训练与测试不再混在同一个脚本中。
2. 实验 2 已拆分为 `train_ablation.py` 和 `test_ablation.py`，旧的 `run_ablation.py` 已删除。
3. 实验 1 的传统模型均使用同一套拼接特征，保证回归模型之间对比公平。
4. 实验 2 必须先运行 `extract_frozen_features.py`，否则训练和测试脚本会提示冻结特征文件缺失。
5. `xgboost` 或 `lightgbm` 如果没有安装，实验 1 训练脚本会自动跳过对应模型。
6. 如果 GPU 版本的 XGBoost / CatBoost 不可用，可以使用 `--no-use-gpu`。LightGBM 默认使用 CPU，只有显式添加 `--lightgbm-use-gpu` 时才会尝试 GPU。
7. 数据中的文本字段存在乱码情况，这可能影响文本模态效果，分析实验结果时需要说明。
