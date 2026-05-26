# 基于机器学习的面部热成像体温异常检测

课程作业实现：使用 UNCC **Charlotte-ThermalFace** 数据集训练 CNN，对人脸热成像进行二分类（正常 / 体温异常）。

## 数据说明

- 图像目录：`dataset/Charlotte-ThermalFace/S1` … `S10`
- 标注 CSV：`dataset/S1.csv` … `S10.csv`（与 [UNCC-ThermalFace](https://github.com/TeCSAR-UNCC/UNCC-ThermalFace) 一致）
- 标签字段 `Sensation`：主观热感觉  
  `-1` 偏冷，`0` 舒适，`1` 偏暖，`2` 偏热  

**二分类规则**（作业要求自行根据标签判断）：

| 类别 | 条件 |
|------|------|
| 正常 (0) | `Sensation` ≤ 0 |
| 异常 (1) | `Sensation` ≥ 1（偏暖 / 偏热，对应发热筛查场景） |

可在 `config.py` 中修改 `ABNORMAL_SENSATION_THRESHOLD`。

## 环境

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 基于环境变量的估计温度标签

除主观 `Sensation` 外，可用 **热图面部区域 + 环境参数** 推算校正温度并生成标签：

1. 从 16-bit 热图 landmark 框内取 **p90 辐射值**
2. 线性校正（拟合系数见 `calibrate_temperature.py`）：

   `T_est = c0·p90 + c1·env-temp + c2·distance + c3·RH + c4·airflow + bias`

3. `T_est >= fever_threshold` → **异常**（阈值由校准脚本在「舒适 vs 偏暖」之间自动取中点）

```bash
python calibrate_temperature.py   # 生成 outputs/temp_calibration.json
python train_temp.py              # 用估计温度标签训练 -> outputs/estimated_temp/
python evaluate_temp.py
```

`config.LABEL_MODE`：`"sensation"` 或 `"estimated_temp"`。估计温度标签是**物理启发 + 环境校正**的近似，不是临床金标准。

## 正面 / 侧面划分

根据 CSV 中有效关键点数量自动标注姿态（与 Charlotte 数据集 72 点 / 43 点一致）：

| 姿态 | 条件 | 说明 |
|------|------|------|
| **frontal**（正面） | `landmark_count >= 60` | 关键点较全（约 72/73 个） |
| **profile**（侧面） | `landmark_count < 60` | 关键点较少（约 43 个） |

阈值可在 `config.py` 的 `FRONTAL_MIN_LANDMARKS` 修改。

```bash
# 导出姿态标注表 pose_manifest.csv
python annotate_pose.py

# 正面、侧面各训练一个模型 -> outputs/frontal、outputs/profile
python train_by_pose.py

# 分别评估两个模型
python evaluate_by_pose.py
```

## 运行（混合全部样本）

```bash
# 探索性分析（样本图、类别统计）
python explore.py

# 训练（输出损失/准确率曲线、最佳权重）
python train.py

# 测试集评估（准确率、精确率、召回率、混淆矩阵）
python evaluate.py
```

结果保存在 `outputs/`：

- `training_curves.png` — 每 epoch 训练/验证损失与准确率
- `best_model.pt` — 验证集最优模型
- `confusion_matrix.png` — 混淆矩阵
- `metrics.json` — 准确率、精确率、召回率、F1

## 项目结构

```
config.py           # 路径与超参数
data_utils.py       # 读图、读标注、16-bit 归一化
dataset_module.py   # Dataset 与数据增强
model.py            # CNN 结构
train.py            # 训练循环
evaluate.py         # 测试评估
explore.py          # 探索性分析
```

## 引用

数据集请引用 Charlotte-ThermalFace / UNCC 官方说明（见 `dataset/README.md` 中的 Google Drive 与论文链接）。
