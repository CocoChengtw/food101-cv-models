#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import math
from typing import Tuple, Optional
import random

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, random_split, Subset
from torchvision import datasets, transforms, models
import timm
from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm
import matplotlib.pyplot as plt

# ========== 基本設定 ==========
PROJECT_DIR = "/home/CocoCheng/CGM-Nutrition"

CONFIG = {
    "dir": PROJECT_DIR,
    "data_dir": "food-101/images",          # 你的圖片根目錄（class 子資料夾）
    "meta_dir": "food-101/meta/",            # 官方 meta 放這裡：classes.txt/train.txt/test.txt
    "output_dir": f"{PROJECT_DIR}/outputs/finetune",     # 產出圖/權重
    "num_classes": 101,
    "resume_from": f"{PROJECT_DIR}/outputs/finetune/best__arch=convnextv2_base__bs=32__lr=1e-06__wd=0.05.pth" ,  # 繼續訓練的 checkpoint 路徑，None 表示不繼續
    
    # 你可以用 grid_sweep 覆蓋以下參數
    "arch": "resnet50",
    "batch_size": 32,
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,             # ResNet/DenseNet/MobileNet 建議 1e-4；ConvNeXt/EffNet/ViT 建議 0.05
    "num_epochs": 25,
    "pretrained": True,
    "freeze_backbone": True,
    "amp": True,
    "grad_accum_steps": 1,
    "label_smoothing": 0.1,

    # 早停
    "early_stop_patience": 5,
    "early_stop_min_delta": 1e-4,

    # split
    "use_official_split": True,       # use official train test split (meta file)
    "val_ratio_from_train": 0.2,      # split 0.1 train as val

    # 優化器 / 調度器
    "optimizer_name": "adamw",        # "adamw" or "adam"
    "scheduler_name": "cosine",       # "cosine" (warmup
    "warmup_epochs": 3,               # cosine warmup epochs
    "seed": 42,
}

# ========== support architectures ==========
SUPPORTED_ARCHS = {
    # ResNet
    "resnet18":  lambda p: models.resnet18(weights=models.ResNet18_Weights.DEFAULT if p else None),
    "resnet34":  lambda p: models.resnet34(weights=models.ResNet34_Weights.DEFAULT if p else None),
    "resnet50":  lambda p: models.resnet50(weights=models.ResNet50_Weights.DEFAULT if p else None),
    "resnet101": lambda p: models.resnet101(weights=models.ResNet101_Weights.DEFAULT if p else None),
    "resnet152": lambda p: models.resnet152(weights=models.ResNet152_Weights.DEFAULT if p else None),

    # MobileNet
    "mobilenet_v2":       lambda p: models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT if p else None),
    "mobilenet_v3_large": lambda p: models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT if p else None),

    # DenseNet
    "densenet169": lambda p: models.densenet169(weights=models.DenseNet169_Weights.DEFAULT if p else None),
    "densenet201": lambda p: models.densenet201(weights=models.DenseNet201_Weights.DEFAULT if p else None),

    # ConvNeXt
    "convnextv1_tiny": lambda p: models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT if p else None),
    "convnextv1_base": lambda p: models.convnext_base(weights=models.ConvNeXt_Base_Weights.DEFAULT if p else None),

    # ConvNeXt-V2
    "convnextv2_base": lambda p: timm.create_model("convnextv2_base.fcmae_ft_in1k", pretrained=p),
    "convnextv2_tiny": lambda p: timm.create_model("convnextv2_tiny.fcmae_ft_in1k", pretrained=p),
    "convnextv2_large": lambda p: timm.create_model("convnextv2_large.fcmae_ft_in1k", pretrained=p),

    # EfficientNet-V2
    "efficientnet_v2_s": lambda p: models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.DEFAULT if p else None),
    "efficientnet_v2_m": lambda p: models.efficientnet_v2_m(weights=models.EfficientNet_V2_M_Weights.DEFAULT if p else None),
    "efficientnet_v2_l": lambda p: models.efficientnet_v2_l(weights=models.EfficientNet_V2_L_Weights.DEFAULT if p else None),

    # ViT
    "vit_b_16": lambda p: models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT if p else None),
    "vit_l_16": lambda p: models.vit_l_16(weights=models.ViT_L_16_Weights.DEFAULT if p else None),
}

# ========== Tools ==========
def _seed_everything(seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def _replace_last_linear_in_sequential(sequential: nn.Sequential, num_classes: int):
    """Replace Sequential last nn.Linear to num_classes. Return (head_params, replaced_prefix)"""
    last_idx = None
    for i in range(len(sequential) - 1, -1, -1):
        if isinstance(sequential[i], nn.Linear):
            last_idx = i
            break
    if last_idx is None:
        raise RuntimeError("No nn.Linear layer found in classifier.")
    in_features = sequential[last_idx].in_features
    sequential[last_idx] = nn.Linear(in_features, num_classes)
    return sequential[last_idx].parameters(), f"classifier.{last_idx}"

def freeze_all_params(model: nn.Module):
    for p in model.parameters():
        p.requires_grad = False

def unfreeze_by_prefixes(model: nn.Module, prefixes):
    """Unfreeeze layers by prefixes (prefixes list, ex. ['layer4.', 'fc.'])"""
    prefixes = list(prefixes or [])
    for name, p in model.named_parameters():
        if any(name.startswith(pref) for pref in prefixes):
            p.requires_grad = True

# ========== Read official meta dataset ==========
class FileListDataset(Dataset):
    """
    Refer to official meta (train.txt/test.txt + classes.txt) and read images from <DIRECTORY>/food-101/images/<class>/<image>.jpg
    """
    def __init__(self, root_dir: str, images_subdir: str, meta_txt: str, classes_txt: str, transform=None):
        self.root_dir = root_dir
        self.images_subdir = images_subdir
        self.transform = transform

        with open(classes_txt, "r") as f:
            classes = [ln.strip() for ln in f if ln.strip()]
        self.class_to_idx = {c: i for i, c in enumerate(classes)}

        self.samples = []
        with open(meta_txt, "r") as f:
            for ln in f:
                rel = ln.strip()  # e.g. "sushi/12345678"
                if not rel:
                    continue
                cls, stem = rel.split("/", 1)
                img_path = os.path.join(self.root_dir, self.images_subdir, cls, stem + ".jpg")
                if not os.path.exists(img_path):
                    continue
                self.samples.append((img_path, self.class_to_idx[cls]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label

# ========== model ==========
def build_model(arch: str, num_classes: int, pretrained: bool, freeze_backbone: bool) -> Tuple[nn.Module, str]:
    if arch not in SUPPORTED_ARCHS:
        raise ValueError(f"Unsupported arch '{arch}'. Supported: {list(SUPPORTED_ARCHS.keys())}")
    model = SUPPORTED_ARCHS[arch](pretrained)

    # 1) ResNet：fc
    if arch.startswith("resnet"):
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        head_params = model.fc.parameters()
        feature_params = (p for n, p in model.named_parameters() if not n.startswith("fc."))

    # 2) DenseNet：classifier (Linear)
    elif arch.startswith("densenet"):
        if not isinstance(model.classifier, nn.Linear):
            raise RuntimeError("Expected DenseNet.classifier to be Linear.")
        in_features = model.classifier.in_features
        model.classifier = nn.Linear(in_features, num_classes)
        head_params = model.classifier.parameters()
        feature_params = (p for n, p in model.named_parameters() if not n.startswith("classifier"))

    # 3-1) MobileNet/ConvNeXt/EfficientNet-V2：Sequential classifier
    elif arch.startswith(("mobilenet", "convnextv1", "efficientnet_v2")):
        if hasattr(model, "classifier") and isinstance(model.classifier, nn.Sequential):
            head_params, replaced_prefix = _replace_last_linear_in_sequential(model.classifier, num_classes)
            feature_params = (p for n, p in model.named_parameters() if not n.startswith(replaced_prefix))
        else:
            raise RuntimeError("Expected a Sequential classifier with a final Linear layer to replace.")
    
    # 3-2) ConvNeXtV2：Sequential classifier: head.fc
    elif arch.startswith("convnextv2"):
        if hasattr(model, "head") and hasattr(model.head, "fc") and isinstance(model.head.fc, nn.Linear):
            in_features = model.head.fc.in_features
            model.head.fc = nn.Linear(in_features, num_classes)
            head_params = model.head.fc.parameters()
            feature_params = (p for n, p in model.named_parameters() if not n.startswith("head.fc"))
        else:
            raise RuntimeError("Expected timm ConvNeXtV2 head.fc (Linear) to replace.")

    # 4) ViT：model.heads / heads.head (Linear)
    elif arch.startswith("vit"):
        if hasattr(model, "heads"):
            if hasattr(model.heads, "head") and isinstance(model.heads.head, nn.Linear):
                in_features = model.heads.head.in_features
                model.heads.head = nn.Linear(in_features, num_classes)
                head_params = model.heads.head.parameters()
                feature_params = (p for n, p in model.named_parameters() if not n.startswith("heads.head"))
            elif isinstance(model.heads, nn.Sequential):
                # Find last linear in Sequential
                last_linear_idx = None
                for i in range(len(model.heads) - 1, -1, -1):
                    if isinstance(model.heads[i], nn.Linear):
                        last_linear_idx = i
                        break
                if last_linear_idx is None:
                    raise RuntimeError("Could not find Linear in ViT heads.")
                in_features = model.heads[last_linear_idx].in_features
                model.heads[last_linear_idx] = nn.Linear(in_features, num_classes)
                head_params = model.heads[last_linear_idx].parameters()
                feature_params = (p for n, p in model.named_parameters() if not n.startswith(f"heads.{last_linear_idx}"))
            else:
                raise RuntimeError("Unexpected ViT heads structure.")
        else:
            raise RuntimeError("ViT model does not have 'heads' attribute.")
    else:
        raise RuntimeError(f"Unhandled architecture family for {arch}")

    if freeze_backbone:
        for p in feature_params:
            p.requires_grad = False

    return model, arch

# ======== Based on arch & N find prefixes for unfreeze blocks + head ========
def _head_prefixes_for_arch(arch: str):
    if arch.startswith("resnet"):
        return ["fc."]
    if arch.startswith("densenet"):
        return ["classifier"]
    if arch.startswith(("mobilenet", "convnextv1", "efficientnet_v2")):
        return ["classifier."]
    if arch.startswith("convnextv2"):
        return ["head.fc"]
    if arch.startswith("vit"):
        return ["heads.head"]
    return []

def infer_lastN_prefixes(model: nn.Module, arch: str, last_n: int) -> list:
    """
    回傳「最後 N 個 block 的參數前綴」+ 不含 head（head 另外用 _head_prefixes_for_arch）。
    不同家族的 block container：
    - ResNet: layer1..layer4（N<=4）
    - DenseNet: features.denseblock1..4
    - MobileNetV3: features.0..N-1
    - ConvNeXt: features.stages.0..3（每個 stage 裡還有多個 blocks；我們以 'features.stages.2.' 這種 stage 前綴為單位）
    - EfficientNet-V2: features.0..K-1
    - ViT: encoder.layers.0..L-1
    """
    last_n = int(max(0, last_n))
    prefixes = []

    if arch.startswith("resnet"):
        stages = ["layer1.", "layer2.", "layer3.", "layer4."]
        take = stages[-last_n:] if last_n > 0 else []
        prefixes.extend(take)

    elif arch.startswith("densenet"):
        # DenseNet features' denseblock1..4
        blocks = [n for n, _ in model.named_modules() if n.startswith("features.denseblock")]
        # Take block's prefixes（denseblockX.）
        blocks = sorted(set([b.split('.')[0] + "." for b in blocks]))
        take = blocks[-last_n:] if last_n > 0 else []
        prefixes.extend([f"features.{t}" for t in take])

    elif arch.startswith("mobilenet"):
        # MobileNetV3: features 是 Sequential；以最後 N 個 index 作為前綴
        if hasattr(model, "features"):
            k = len(model.features)
            idxs = list(range(max(0, k - last_n), k)) if last_n > 0 else []
            prefixes.extend([f"features.{i}." for i in idxs])

    elif arch.startswith("convnextv1"):
        # 以 stage 為單位（stages.0..3）
        # 若想更細，可再往內探 blocks；這裡先用 stage 粒度
        stage_prefixes = [n + "." for n, m in model.named_modules() if n.startswith("features.stages.") and n.count('.') == 2]
        stage_prefixes = sorted(set(stage_prefixes))
        take = stage_prefixes[-last_n:] if last_n > 0 else []
        prefixes.extend(take)
    
    elif arch.startswith("convnextv2"):
    # timm ConvNeXt v2：stages.0..3
        stage_prefixes = [n + "." for n, _ in model.named_modules() if n.startswith("stages.") and n.count('.') == 1]
        stage_prefixes = sorted(set(stage_prefixes))
        take = stage_prefixes[-last_n:] if last_n > 0 else []
        prefixes.extend(take)

    elif arch.startswith("efficientnet_v2"):
        # EfficientNetV2: features 是 Sequential；取最後 N 個 index
        if hasattr(model, "features"):
            k = len(model.features)
            idxs = list(range(max(0, k - last_n), k)) if last_n > 0 else []
            prefixes.extend([f"features.{i}." for i in idxs])

    elif arch.startswith("vit"):
        # ViT: encoder.layers.*（最後 N 層 Transformer block）
        if hasattr(model, "encoder") and hasattr(model.encoder, "layers"):
            k = len(model.encoder.layers)
            idxs = list(range(max(0, k - last_n), k)) if last_n > 0 else []
            prefixes.extend([f"encoder.layers.{i}." for i in idxs])

    return prefixes

# ========== Trainer ==========
class FoodResNetTrainer:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

        os.makedirs(self.output_dir, exist_ok=True)
        _seed_everything(int(getattr(self, "seed", 42)))

        self.resume_from = getattr(self, "resume_from", None)
        self.start_epoch = 0

        # device
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")
        print(f"[Device] {self.device}")

        self.model: Optional[nn.Module] = None
        self.optimizer: Optional[optim.Optimizer] = None
        self.scheduler = None
        self.criterion = None

        self.train_losses, self.train_accuracies = [], []
        self.val_losses, self.val_accuracies, self.val_top5_accuracies = [], [], []
        self.best_val_top1 = 0.0
        self.best_val_top5 = 0.0

    # Data augment & normalize
    def setup_data_transforms(self):
        train_tf = transforms.Compose([
            transforms.Resize(256),
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])
        val_tf = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])
        return train_tf, val_tf

    # Load datasets
    def load_datasets(self):
        print("[Data] Loading datasets...")
        train_tf, val_tf = self.setup_data_transforms()

        classes_txt = os.path.join(self.dir, self.meta_dir, "classes.txt")
        train_txt   = os.path.join(self.dir, self.meta_dir, "train.txt")
        test_txt    = os.path.join(self.dir, self.meta_dir, "test.txt")

        if self.use_official_split and all(os.path.exists(p) for p in [classes_txt, train_txt, test_txt]):
            print(f"[Split] Using OFFICIAL split from: {self.meta_dir}")

            # root_dir=self.dir, images_subdir=basename(self.data_dir)
            full_train = FileListDataset(self.dir, self.data_dir, train_txt, classes_txt, transform=train_tf)
            print(f"[Info] Official TRAIN images: {len(full_train)}")

            val_ratio = float(self.val_ratio_from_train)
            val_size  = max(1, int(len(full_train) * val_ratio))
            train_size = len(full_train) - val_size

            train_dataset, val_dataset = random_split(
                full_train, [train_size, val_size],
                generator=torch.Generator().manual_seed(int(getattr(self, "seed", 42)))
            )

            # val transform
            assert isinstance(val_dataset, Subset)
            val_dataset.dataset.transform = val_tf

            self._official_meta = {
                "classes_txt": classes_txt,
                "test_txt": test_txt,
                "val_tf": val_tf,
            }
            return train_dataset, val_dataset

        # If there's no official meta, do random 80/20 split
        print("[Split] OFFICIAL meta not found or disabled; using random 80/20 split.")
        full_dataset = datasets.ImageFolder(root=self.data_dir, transform=train_tf)
        train_size = int(0.8 * len(full_dataset))
        val_size = len(full_dataset) - train_size
        train_dataset, val_dataset = random_split(
            full_dataset, [train_size, val_size],
            generator=torch.Generator().manual_seed(int(getattr(self, "seed", 42)))
        )
        val_dataset.dataset.transform = val_tf
        self._official_meta = None
        return train_dataset, val_dataset

    def _build_scheduler(self, optimizer):
        name = str(getattr(self, "scheduler_name", "cosine")).lower()
        if name == "none":
            return None
        if name == "cosine":
            # Cosine Annealing with warmup
            warmup = int(getattr(self, "warmup_epochs", 3))
            total = int(self.num_epochs)

            def lr_lambda(epoch: int) -> float:
                if warmup > 0 and epoch < warmup:
                    return float(epoch + 1) / float(warmup)
                # cosine from [warmup, total]
                t = (epoch - warmup) / max(1, (total - warmup))
                return 0.5 * (1.0 + math.cos(math.pi * t))

            return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
        else:
            # StepLR
            return optim.lr_scheduler.StepLR(optimizer, step_size=max(1, self.num_epochs // 3), gamma=0.1)

    def setup_model(self):
        print(f"[Model] {self.arch} | pretrained={self.pretrained} | freeze_backbone={self.freeze_backbone}")
        self.model, _ = build_model(self.arch, self.num_classes, self.pretrained, freeze_backbone=False)
        self.model = self.model.to(self.device)

        # 1) Freeze all, then unfreeze by prefixes
        freeze_all_params(self.model)
        train_prefixes = getattr(self, "train_prefixes", [])
        # If no prefixes, then only train head（fc/classifier/heads.head）
        if not train_prefixes:
            if self.arch.startswith("resnet"):
                train_prefixes = ["fc."]
            elif self.arch.startswith("densenet"):
                train_prefixes = ["classifier"]
            elif self.arch.startswith(("mobilenet", "convnextv1", "efficientnet_v2")):
                train_prefixes = ["classifier."]
            elif self.arch.startswith("convnextv2"):
                train_prefixes = ["head.fc"]
            elif self.arch.startswith("vit"):
                train_prefixes = ["heads.head"]
            else:
                train_prefixes = []
        unfreeze_by_prefixes(self.model, train_prefixes)

        # 2) loss
        ls = float(getattr(self, "label_smoothing", 0.0))
        self.criterion = nn.CrossEntropyLoss(label_smoothing=ls)

        # 3) Param group + discriminative LR
        base_lr = self.learning_rate
        head_lr_mult = float(getattr(self, "head_lr_mult", 1.0))
        body_lr_mult = float(getattr(self, "body_lr_mult", 0.1))

        # Identify head
        head_prefixes = []
        if self.arch.startswith("resnet"):
            head_prefixes = ["fc."]
        elif self.arch.startswith("densenet"):
            head_prefixes = ["classifier"]
        elif self.arch.startswith(("mobilenet", "convnextv1", "efficientnet_v2")):
            head_prefixes = ["classifier."]
        elif self.arch.startswith("convnextv2"):
            head_prefixes = ["head.fc"]
        elif self.arch.startswith("vit"):
            head_prefixes = ["heads.head"]

        head_params, body_params = [], []
        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if any(name.startswith(hp) for hp in head_prefixes):
                head_params.append(p)
            else:
                body_params.append(p)

        opt_name = str(getattr(self, "optimizer_name", "adamw")).lower()
        Opt = optim.AdamW if opt_name == "adamw" else optim.Adam
        param_groups = []
        if head_params:
            param_groups.append({"params": head_params, "lr": base_lr * head_lr_mult, "weight_decay": self.weight_decay})
        if body_params:
            param_groups.append({"params": body_params, "lr": base_lr * body_lr_mult, "weight_decay": self.weight_decay})
        # Unfreeze head，body_params would be empty: OK
        self.optimizer = Opt(param_groups)

        self.scheduler = self._build_scheduler(self.optimizer)

        try:
            torch.backends.cudnn.benchmark = True
        except Exception:
            pass

    def _load_checkpoint(self, path: str):
        print(f"[Resume] Loading checkpoint from {path}")
        blob = torch.load(path, map_location=self.device)

        # 先建好 model/optimizer/scheduler
        self.setup_model()

        # 分辨是 checkpoint 還是純 state_dict
        is_checkpoint = isinstance(blob, dict) and ("model_state" in blob or "state_dict" in blob)

        if is_checkpoint and "model_state" in blob:
            # 正常的完整 checkpoint 流程
            state_dict = blob["model_state"]
            self.model.load_state_dict(state_dict)

            if blob.get("optimizer_state") and self.optimizer is not None:
                self.optimizer.load_state_dict(blob["optimizer_state"])
            if blob.get("scheduler_state") and self.scheduler is not None:
                self.scheduler.load_state_dict(blob["scheduler_state"])

            # 還原訓練進度
            self.start_epoch = int(blob.get("epoch", -1)) + 1
            self.best_val_top1 = float(blob.get("best_val_top1", 0.0))
            self.best_val_top5 = float(blob.get("best_val_top5", 0.0))
            self.train_losses = blob.get("train_losses", [])
            self.val_losses = blob.get("val_losses", [])
            self.val_accuracies = blob.get("val_accuracies", [])
            self.val_top5_accuracies = blob.get("val_top5_accuracies", [])
            self._patience_counter = int(blob.get("patience_counter", 0))
            self._best_val_loss = float(blob.get("best_val_loss", float("inf")))

            print(f"[Resume] Full checkpoint loaded. Continue from epoch {self.start_epoch}.")

        else:
            # 純 state_dict（例如 best__arch=... .pth）
            # blob 可能直接就是 state_dict，或某些框架會用 "state_dict" 包住
            state_dict = blob.get("state_dict", blob)
            try:
                self.model.load_state_dict(state_dict, strict=True)
            except RuntimeError as e:
                print(f"[Resume] Strict load failed, retry with strict=False.\n{e}")
                self.model.load_state_dict(state_dict, strict=False)

            # 沒有 optimizer/scheduler 狀態 → 視為「從權重暖啟」，重新開始新訓練
            self.start_epoch = 0
            self._patience_counter = 0
            self._best_val_loss = float("inf")
            # 不覆寫 best_val_top1/5，保持當前（預設 0.0）
            print("[Resume] Loaded weights only (no optimizer/scheduler). Start from epoch 0 as fresh training.")

    # Single epoch：train
    def train_epoch(self, train_loader: DataLoader):
        self.model.train()
        running_loss, correct, total = 0.0, 0, 0

        amp_enabled = bool(self.amp and (self.device.type == "cuda"))
        scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

        self.optimizer.zero_grad(set_to_none=True)
        for step, (data, target) in enumerate(tqdm(train_loader, desc="Training", leave=False)):
            data, target = data.to(self.device), target.to(self.device)

            with torch.cuda.amp.autocast(enabled=amp_enabled):
                output = self.model(data)
                loss = self.criterion(output, target) / int(self.grad_accum_steps)

            scaler.scale(loss).backward()

            # Accumulate gradients
            if (step + 1) % int(self.grad_accum_steps) == 0:
                scaler.step(self.optimizer)
                scaler.update()
                self.optimizer.zero_grad(set_to_none=True)

            running_loss += loss.item() * int(self.grad_accum_steps)
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

        return running_loss / max(1, len(train_loader)), 100.0 * correct / max(1, total)

    # Val / Test
    @torch.no_grad()
    def validate_epoch(self, val_loader: DataLoader):
        self.model.eval()
        running_loss, correct1, correct5, total = 0.0, 0, 0, 0

        for data, target in tqdm(val_loader, desc="Validation", leave=False):
            data, target = data.to(self.device), target.to(self.device)
            output = self.model(data)
            loss = self.criterion(output, target)
            running_loss += loss.item()

            # top-1
            _, pred1 = output.max(1)
            correct1 += pred1.eq(target).sum().item()

            # top-5
            k = min(5, output.size(1))
            top5 = torch.topk(output, k=k, dim=1).indices
            correct5 += (top5.eq(target.view(-1, 1))).any(dim=1).sum().item()

            total += target.size(0)

        val_loss = running_loss / max(1, len(val_loader))
        top1 = 100.0 * correct1 / max(1, total)
        top5 = 100.0 * correct5 / max(1, total)
        return val_loss, top1, top5

    # Evaluate with offical test dataset
    def evaluate_test(self, batch_size: Optional[int] = None):
        if not getattr(self, "_official_meta", None):
            print("[TEST] Official meta unavailable. Skipping test evaluation.")
            return None
        classes_txt = self._official_meta["classes_txt"]
        test_txt    = self._official_meta["test_txt"]
        val_tf      = self._official_meta["val_tf"]

        test_ds = FileListDataset(self.dir, self.data_dir, test_txt, classes_txt, transform=val_tf)
        bs = int(batch_size or self.batch_size)
        test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=int(os.getenv("NUM_WORKERS", "2")),
                                 pin_memory=(self.device.type != "cpu"))
        loss, top1, top5 = self.validate_epoch(test_loader)
        print(f"[TEST] Loss: {loss:.4f} | Top-1: {top1:.2f}% | Top-5: {top5:.2f}%")
        return loss, top1, top5

    # Plot training history
    def plot_training_history(self, arch: str, bs: int, lr: float, wd: float):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        ax1.plot(self.train_losses, label="Train Loss")
        ax1.plot(self.val_losses, label="Val Loss")
        ax1.set_title("Loss")
        ax1.set_xlabel("Epoch")
        ax1.grid(True)
        ax1.legend()

        ax2.plot(self.train_accuracies, label="Train Acc")
        ax2.plot(self.val_accuracies, label="Val Top-1")
        ax2.plot(self.val_top5_accuracies, label="Val Top-5")
        ax2.set_title("Accuracy (%)")
        ax2.set_xlabel("Epoch")
        ax2.grid(True)
        ax2.legend()

        plt.tight_layout()
        os.makedirs(self.output_dir, exist_ok=True)

        fixed_png = os.path.join(self.output_dir, "training_history.png")
        plt.savefig(fixed_png, dpi=300, bbox_inches="tight")

        # Save for manual identification
        nice_png = os.path.join(self.output_dir, f"training_history__{arch}__bs{bs}__lr{lr}__wd{wd}.png")
        plt.savefig(nice_png, dpi=300, bbox_inches="tight")

        plt.close(fig)
        print(f"[Plot] Saved to {fixed_png} and {nice_png}")

    # Train loop
    def train(self):
        # Dataloader
        train_dataset, val_dataset = self.load_datasets()
        num_workers = int(os.getenv("NUM_WORKERS", "2"))
        pin = (self.device.type != "cpu")
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True,
                                  num_workers=num_workers, pin_memory=pin, persistent_workers=False)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False,
                                num_workers=num_workers, pin_memory=pin, persistent_workers=False)

        # # Model / Opt / Sched
        # self.setup_model()
        # Model / Opt / Sched + resume/init
        if self.resume_from:
            # 會在裡面呼叫 setup_model 並還原 optimizer/scheduler/曲線/早停等
            self._load_checkpoint(self.resume_from)
        else:
            self.setup_model()
            if self.init_from_weights:
                self._init_from_any_weights(self.init_from_weights)


        # Early stopping
        best_val_loss = float("inf")
        patience_counter = 0

        best_model_path = os.path.join(
            self.output_dir,
            f"best__arch={self.arch}__bs={self.batch_size}__lr={self.learning_rate}__wd={self.weight_decay}.pth"
        )

        print(f"\n[Train] epochs={self.num_epochs}  arch={self.arch}  bs={self.batch_size}  lr={self.learning_rate}  wd={self.weight_decay}")
        print("=" * 70)

        for epoch in range(self.start_epoch, self.num_epochs):
            print(f"\nEpoch {epoch+1}/{self.num_epochs}\n" + "-" * 50)
            tr_loss, tr_acc = self.train_epoch(train_loader)
            va_loss, va_top1, va_top5 = self.validate_epoch(val_loader)

            self.train_losses.append(tr_loss)
            self.train_accuracies.append(tr_acc)
            self.val_losses.append(va_loss)
            self.val_accuracies.append(va_top1)
            self.val_top5_accuracies.append(va_top5)

            if self.scheduler is not None:
                self.scheduler.step()

            print(f"[Epoch] TrainLoss={tr_loss:.4f} | ValLoss={va_loss:.4f} | ValTop1={va_top1:.2f}% | ValTop5={va_top5:.2f}% | LR={self.optimizer.param_groups[0]['lr']:.6f}")

            # Early stopping
            if va_loss < best_val_loss - float(self.early_stop_min_delta):
                best_val_loss = va_loss
                self.best_val_top1 = va_top1
                self.best_val_top5 = va_top5
                patience_counter = 0
                torch.save(self.model.state_dict(), best_model_path)
                print(f"[BEST] Saved -> {best_model_path}")
            else:
                patience_counter += 1
                print(f"[EarlyStop] No improvement ({patience_counter}/{self.early_stop_patience})")
                if patience_counter >= int(self.early_stop_patience):
                    print("[EarlyStop] Triggered.")
                    break

        # Plot training history
        self.plot_training_history(self.arch, self.batch_size, self.learning_rate, self.weight_decay)

        print("\n" + "=" * 70)
        print(f"[Done] Best Val Top-1: {self.best_val_top1:.2f}% | Top-5: {self.best_val_top5:.2f}%")
        print(f"[Best Model] {best_model_path}")

        # Offical test evaluation
        if self.use_official_split and getattr(self, "_official_meta", None):
            print("\n[Eval] Official TEST:")
            # Load best model
            self.model.load_state_dict(torch.load(best_model_path, map_location=self.device))
            self.evaluate_test(batch_size=self.batch_size)

        return best_model_path


def main():
    trainer = FoodResNetTrainer(**CONFIG)
    trainer.train()


if __name__ == "__main__":
    main()