# CV Model Experiments

CV Architectures [(Reference Table)](https://docs.pytorch.org/vision/main/models.html)

- resnet18, resnet50, resnet101, resnet152
- mobilenet_v3_large
- densenet169, densenet201
- convnext_tiny, convnext_base
- efficientnet_v2_s, efficientnet_v2_m, efficientnet_v2_l
- vit_b_16, vit_l_16

## Dataset

This project uses the Food-101 dataset:
https://www.kaggle.com/datasets/dansbecker/food-101

Please download the dataset manually and extract it under:

datasets/food101/
    ├── images/
    └── meta/

The training script will automatically detect the structure.

## Training Setup
```python
"early_stop_patience": [5],
"early_stop_min_delta": [5e-4],
"learning_rate": [1e-3, 3e-4, 5e-4, 1e-4],
"freeze_backbone": [True, False], # unfreeze last few layers

if arch.startswith(("resnet", "mobilenet", "densenet")):
    params["optimizer_name"] = "adam"
    params["weight_decay"] = 1e-5
    params["scheduler_name"] = "none"
    params["warmup_epochs"] = 0
elif arch.startswith(("convnext", "efficientnet_v2", "vit")):
    params["optimizer_name"] = "adamw"
    params["weight_decay"] = 5e-2
    params["scheduler_name"] = "cosine"
    params["warmup_epochs"] = 5
```

### Estimated Training Time
- **Fine-tuning all layers:** ~3–4 hours per model  
- **Training classifier head only:** ~0.5 hour per model  

## Training Tutorial: Multi-Experiment Runner

The `grid_sweep.py` script uses existing `FoodResNetTrainer` (from `finetune_Extraction.py`) to automatically run multiple experiments and log results in a structured format.

```python
python grid_sweep.py
```

Edit `PARAM_GRID`

At the top of the file, modify `PARAM_GRID` to control architectures, batch sizes, learning rates, number of epochs, and whether to freeze the backbone or use pretrained weights.

```python
PARAM_GRID = {
    "arch": ["convnext_tiny", "convnext_base", "efficientnet_v2_s", "vit_b_16"],
    "batch_size": [32],
    "epochs": [80],
    "learning_rate": [1e-4, 3e-4, 5e-4, 1e-3],
    "freeze_backbone": [True, False],
    "unfreeze_last_n": ["all", "last4"],   # all = no partial unfreeze, last4 = last 4 layers
    "optimizer_name": ["adam", "adamw"],
    "scheduler_name": ["none", "cosine"],
    "weight_decay": [1e-5, 5e-2],
    "warmup_epochs": [0, 5],
    "use_pretrained": [True],
    "amp": [True],
    "seed": [42],
}
```

* Note: the script automatically adjusts optimizer/scheduler settings based on the model name (e.g., `adamw` + `cosine` for ConvNeXt/EfficientNet/ViT).


## Results

- Best Architecture Choices:
    - convnext_tiny, convnext_base
    - efficientnet_v2_s, efficientnet_v2_m, efficientnet_v2_l
    - vit_b_16, vit_l_16

* Model weights → `outputs/finetune/best_<arch_param>.pth`
* Training curves → `outputs/finetune/training_history_<arch_param>.png`
* Consolidated CSV → `runs/sweep_results.csv`

You can safely increase the number of epochs or add new parameter combinations later; new results will be appended to the same CSV file.


## Freezing & Partial Unfreezing Strategy
* freeze_backbone=True, unfreeze_policy='head' → Train only the classifier head (fast, less compute, lower ceiling).
* freeze_backbone=False, unfreeze_policy='all' → Fine-tune all layers (best performance, risk of overfitting).
* freeze_backbone=True, unfreeze_last_n=4 → Recommended middle ground: unfreeze the last 3 stages + classifier for stability.

## Model Comparison (Top-1 / Top-5 Accuracy)
### ResNet Family
| **Model** | **Param (M)** | **Freeze=False LR=1e-3** | **Freeze=True LR=1e-4** | **Freeze=True LR=3e-4** | **Freeze=True LR=1e-3** |
| :-------- | :-----------: | :----------------------: | :---------------------: | :---------------------: | :---------------------: |
| resnet18  |      11.7     |     **66.93 / 90.74**    |    **63.23 / 88.19**    |    **64.34 / 88.68**    |    **62.95 / 87.94**    |
| resnet50  |      25.6     |     **74.09 / 94.04**    |    **70.18 / 91.75**    |    **71.94 / 92.85**    |    **71.23 / 92.30**    |
| resnet101 |      44.5     |     **75.55 / 94.08**    |    **69.03 / 91.04**    |    **70.05 / 91.91**    |    **69.11 / 90.88**    |
| resnet152 |      60.2     |     **73.70 / 93.67**    |    **68.73 / 91.62**    |    **69.17 / 91.56**    |    **68.61 / 91.21**    |

### MobileNet Family
| **Model**          | **Param (M)** | **Freeze=False LR=1e-3** | **Freeze=True LR=1e-4** | **Freeze=True LR=3e-4** | **Freeze=True LR=1e-3** |
| :----------------- | :-----------: | :----------------------: | :---------------------: | :---------------------: | :---------------------: |
| mobilenet_v3_large |      5.5      |     **73.61 / 93.31**    |    **67.65 / 90.45**    |    **67.74 / 90.42**    |    **67.35 / 90.24**    |

### DenseNet Family
| **Model**   | **Param (M)** | **Freeze=False LR=1e-3** | **Freeze=True LR=1e-4** | **Freeze=True LR=3e-4** | **Freeze=True LR=1e-3** |
| :---------- | :-----------: | :----------------------: | :---------------------: | :---------------------: | :---------------------: |
| densenet169 |      14.1     |     **76.03 / 94.37**    |    **72.60 / 93.09**    |    **71.75 / 92.86**    |    **70.84 / 92.23**    |
| densenet201 |      20.0     |     **74.43 / 93.79**    |    **73.15 / 92.69**    |    **72.33 / 92.54**    |    **70.34 / 91.72**    |

### ConvNeXt Family
| **Model**     | **Param (M)** | **Freeze=False LR=1e-4** | **Freeze=False LR=3e-4** | **Freeze=True LR=3e-4** | **Freeze=True LR=1e-3** | **Un-Freeze last4 LR=1e-4** |
| :------------ | :-----------: | :----------------------: | :----------------------: | :---------------------: | :---------------------: | :-------------------------: |
| convnext_tiny |      28.6     |     **85.48 / 97.87**    |     **85.13 / 97.63**    |    **81.79 / 96.60**    |    **81.76 / 96.62**    |      **81.69 / 96.53**      |
| convnext_base |      88.6     |     **87.89 / 98.31**    |     **87.20 / 98.18**    |    **83.08 / 97.22**    |    **83.42 / 97.41**    |      **83.24 / 97.32**      |

### EfficientNetV2 Family
| **Model**         | **Param (M)** | **Freeze=False LR=1e-4** | **Freeze=False LR=3e-4** | **Freeze=False LR=5e-4** | **Freeze=True LR=1e-4** | **Freeze=True LR=3e-4** | **Freeze=True LR=1e-3** | **Un-Freeze last4 LR=1e-4** |
| :---------------- | :-----------: | :----------------------: | :----------------------: | :----------------------: | :---------------------: | :---------------------: | :---------------------: | :-------------------------: |
| efficientnet_v2_s |      21.5     |     **85.42 / 97.61**    |     **85.37 / 97.76**    |     **84.01 / 97.19**    |    **58.64 / 84.95**    |    **58.46 / 84.82**    |    **59.18 / 85.54**    |      **84.48 / 97.38**      |
| efficientnet_v2_m |      54.1     |     **84.36 / 97.53**    |             –            |     **83.90 / 97.23**    |    **53.35 / 82.28**    |    **54.80 / 82.84**    |    **54.71 / 82.88**    |      **83.15 / 96.94**      |
| efficientnet_v2_l |     118.5     |     **87.68 / 98.19**    |             –            |     **86.53 / 97.92**    |    **70.19 / 91.52**    |    **70.66 / 91.80**    |    **71.27 / 91.99**    |      **87.05 / 97.97**      |

### Vision Transformer Family
| **Model** | **Param (M)** | **Freeze=False LR=1e-4** | **Freeze=False LR=5e-4** | **Freeze=True LR=1e-4** | **Freeze=True LR=3e-4** | **Freeze=True LR=1e-3** | **Un-Freeze last4 LR=1e-4** |
| :-------- | :-----------: | :----------------------: | :----------------------: | :---------------------: | :---------------------: | :---------------------: | :-------------------------: |
| vit_b_16  |      86.6     |     **83.25 / 96.96**    |     **79.08 / 96.14**    |    **79.51 / 95.96**    |    **80.42 / 96.32**    |    **79.47 / 96.15**    |      **80.25 / 96.31**      |
| vit_l_16  |     304.3     |     **86.02 / 97.86**    |     **80.36 / 96.18**    |    **80.73 / 96.35**    |    **81.07 / 96.33**    |    **80.09 / 96.12**    |      **81.16 / 96.33**      |

- Training Param Combination Suggestions
    - Finetune all layer + LR 1e-4
    - Unfreeze last 4 layers (3 layers + classifier) + LR 1e-4
