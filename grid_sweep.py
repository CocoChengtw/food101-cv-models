#!/usr/bin/env python3
import os
import csv
import itertools
import time
import gc
import traceback
import torch

from finetune_Extraction import CONFIG as DEFAULT_CONFIG, FoodResNetTrainer
from finetune_Extraction import SUPPORTED_ARCHS, build_model
from finetune_Extraction import infer_lastN_prefixes, _head_prefixes_for_arch


# ============================================================
# Build PARAM_GRID
# ============================================================
PARAM_GRID = {
    "arch": [
        # "resnet18", "resnet50", "resnet101", "resnet152",
        # "mobilenet_v3_large",
        # "densenet169", "densenet201",
        # "convnextv1_tiny", "convnextv1_base",
        # "efficientnet_v2_s", "efficientnet_v2_m", "efficientnet_v2_l",
        # "vit_b_16", "vit_l_16",
        # "convnextv2_tiny", 
        "convnextv2_base", 
        # "convnextv2_large",
    ],
    "resume_from": ["/home/CocoCheng/CGM-Nutrition/outputs/finetune/best__arch=convnextv2_base__bs=32__lr=1e-06__wd=0.05.pth"], # continue training previous checkpoint, None for fresh start
    "batch_size": [32],
    "learning_rate": [1e-6], # 1e-3, 1e-4, 3e-4, 5e-4, 
    "num_epochs": [82],
    "pretrained": [True],
    "freeze_backbone": [False],  # False, True
    "unfreeze_policy": ["all"],  # all = no partial unfreeze, last4 = last 4 layers, head = head only
    "head_lr_mult": [1.0],
    "body_lr_mult": [0.1],
    "amp": [True],
    "grad_accum_steps": [1],
    "early_stop_patience": [5],
    "early_stop_min_delta": [5e-4],
    "weight_decay": [1e-4],
    "optimizer_name": ["adam"],
    "scheduler_name": ["none"],
    "warmup_epochs": [0],
}
RUNS_ROOT = "runs"


# ============================================================
# Utilities
# ============================================================
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def cuda_sanitize():
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass
    gc.collect()


def arch_supported(arch: str) -> bool:
    """confirm if architecture is supported (can be built)"""
    if arch not in SUPPORTED_ARCHS:
        return False
    try:
        _m, _ = build_model(
            arch=arch,
            num_classes=DEFAULT_CONFIG.get("num_classes", 101),
            pretrained=True,
            freeze_backbone=True,
        )
        del _m
        return True
    except Exception as e:
        print(f"[arch_supported:FAIL] {arch} -> {e}")
        return False


def make_run_name(params: dict) -> str:
    parts = [
        f"arch={params['arch']}",
        f"unfreeze_policy={params.get('unfreeze_policy', '')}",
        f"bs={params['batch_size']}",
        f"lr={params['learning_rate']}",
        f"ep={params['num_epochs']}",
        f"opt={params.get('optimizer_name', '')}",
        f"sched={params.get('scheduler_name', '')}",
        f"warmup={params.get('warmup_epochs', 0)}",
        f"wd={params.get('weight_decay', '')}",
        f"freeze={int(params['freeze_backbone'])}",
        f"amp={int(params.get('amp', True))}",
        f"accum={params.get('grad_accum_steps', 1)}",
    ]
    return "__".join(parts)


def _safe_rename(src, dst):
    try:
        if src and os.path.exists(src):
            os.replace(src, dst)
            return dst
    except Exception:
        pass
    return ""


# ============================================================
# Training
# ============================================================
def try_train_once(params, base_dir, data_dir, meta_dir, num_classes):
    fixed_out_dir = DEFAULT_CONFIG.get("output_dir")

    trainer = FoodResNetTrainer(
        dir=base_dir,
        data_dir=data_dir,
        output_dir=fixed_out_dir,
        meta_dir=meta_dir,
        use_official_split=True,
        val_ratio_from_train=DEFAULT_CONFIG.get("val_ratio_from_train", 0.1),
        num_classes=num_classes,
        batch_size=params["batch_size"],
        learning_rate=params["learning_rate"],
        num_epochs=params["num_epochs"],
        arch=params["arch"],
        unfreeze_policy=params["unfreeze_policy"],
        pretrained=params["pretrained"],
        freeze_backbone=params["freeze_backbone"],
        train_prefixes=params.get("train_prefixes", []),
        head_lr_mult=params.get("head_lr_mult", 1.0),
        body_lr_mult=params.get("body_lr_mult", 0.1),
        amp=params.get("amp", True),
        grad_accum_steps=params.get("grad_accum_steps", 1),
        early_stop_patience=params.get("early_stop_patience", 3),
        early_stop_min_delta=params.get("early_stop_min_delta", 1e-4),
        weight_decay=params.get("weight_decay", 1e-4),
        optimizer_name=params.get("optimizer_name", "adam"),
        scheduler_name=params.get("scheduler_name", "none"),
        warmup_epochs=params.get("warmup_epochs", 0),
        resume_from=params.get("resume_from", None),
    )

    os.environ.setdefault("NUM_WORKERS", "2")
    try:
        torch.backends.cudnn.benchmark = True
    except Exception:
        pass

    best_model_path = trainer.train()
    best_val_top1 = getattr(trainer, "best_val_top1", None)
    best_val_top5 = getattr(trainer, "best_val_top5", None)

    # rename
    run_name = make_run_name(params)
    if isinstance(best_model_path, str) and best_model_path:
        new_best = os.path.join(fixed_out_dir, f"best__{run_name}.pth")
        best_model_path = _safe_rename(best_model_path, new_best)

    hist_src = os.path.join(fixed_out_dir, "training_history.png")
    history_png = ""
    if os.path.exists(hist_src):
        hist_dst = os.path.join(fixed_out_dir, f"training_history__{run_name}.png")
        history_png = _safe_rename(hist_src, hist_dst)

    test_top1, test_top5 = "", ""
    if getattr(trainer, "_official_meta", None):
        res = trainer.evaluate_test(batch_size=params["batch_size"])
        if res:
            _, test_top1, test_top5 = res

    return best_model_path, best_val_top1, best_val_top5, history_png, test_top1, test_top5


def train_with_oom_backoff(params, base_dir, data_dir, meta_dir, num_classes):
    start_bs = int(params["batch_size"])
    bs_candidates = sorted({start_bs // (2 ** i) for i in range(0, 6) if start_bs // (2 ** i) >= 1}, reverse=True)

    last_err = None
    for bs in bs_candidates:
        cuda_sanitize()
        trial = params.copy()
        trial["batch_size"] = bs
        print(f"[TRY] arch={trial['arch']} bs={bs} lr={trial['learning_rate']} ep={trial['num_epochs']} opt={trial.get('optimizer_name')} sched={trial.get('scheduler_name')}")

        try:
            best_model_path, top1, top5, hist, test_top1, test_top5 = try_train_once(trial, base_dir, data_dir, meta_dir, num_classes)
            print(f"[OK] arch={trial['arch']} bs={bs} Top1={top1} Top5={top5} TestTop1={test_top1} TestTop5={test_top5}")
            return best_model_path, top1, top5, bs, hist, test_top1, test_top5
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"[OOM] batch_size={bs} -> trying smaller batch…")
                last_err = e
                continue
            else:
                traceback.print_exc()
                raise
        except Exception as e:
            traceback.print_exc()
            raise
        finally:
            cuda_sanitize()

    # last fallback
    trial = params.copy()
    trial["batch_size"] = 1
    trial["freeze_backbone"] = True
    print("[TRY-LAST] bs=1 & freeze_backbone=True")
    try:
        best_model_path, top1, top5, hist, test_top1, test_top5 = try_train_once(trial, base_dir, data_dir, meta_dir, num_classes)
        print(f"[OK-LAST] arch={trial['arch']} bs=1 Top1={top1} Top5={top5}")
        return best_model_path, top1, top5, 1, hist, test_top1, test_top5
    except Exception as e:
        last_err = e

    if last_err:
        raise last_err
    raise RuntimeError("Training failed for unknown reasons.")


# ============================================================
# Main
# ============================================================
def main():
    base_dir = DEFAULT_CONFIG.get("dir", ".")
    data_dir = DEFAULT_CONFIG.get("data_dir", "food-101/images")
    meta_dir = DEFAULT_CONFIG.get("meta_dir", "food-101/meta")
    num_classes = DEFAULT_CONFIG.get("num_classes", 101)

    runs_root_abs = os.path.join(base_dir, RUNS_ROOT)
    ensure_dir(runs_root_abs)
    results_csv = os.path.join(runs_root_abs, "sweep_results.csv")

    if not os.path.exists(results_csv):
        with open(results_csv, "w", newline="") as f:
            csv.writer(f).writerow([
                "timestamp","run_name","arch", "unfreeze_policy",
                "batch_size_requested","batch_size_used",
                "learning_rate","num_epochs","optimizer_name","scheduler_name","warmup_epochs",
                "weight_decay","pretrained","freeze_backbone","amp","grad_accum_steps",
                "best_val_top1","best_val_top5","test_top1","test_top5",
                "best_model_path","history_png","status","note"
            ])

    keys = list(PARAM_GRID.keys())
    combos = list(itertools.product(*[PARAM_GRID[k] for k in keys]))
    print(f"Running {len(combos)} experiments...")

    for combo in combos:
        params = dict(zip(keys, combo))

        # =============================
        # Family override
        # =============================
        arch = params["arch"]
        params["early_stop_min_delta"] = 5e-4

        if arch.startswith(("resnet", "mobilenet", "densenet")):
            params["optimizer_name"] = "adam"
            params["weight_decay"] = 1e-5
            params["scheduler_name"] = "none"
            params["warmup_epochs"] = 0
        elif arch.startswith(("convnextv1", "convnextv2", "efficientnet_v2", "vit")):
            params["optimizer_name"] = "adamw"
            params["weight_decay"] = 5e-2
            params["scheduler_name"] = "cosine"
            params["warmup_epochs"] = 5
        else:
            params["optimizer_name"] = "adam"
            params["learning_rate"] = 1e-3
            params["weight_decay"] = 1e-4
            params["scheduler_name"] = "none"
            params["warmup_epochs"] = 0

        run_name = make_run_name(params)

        # === based on different arch & strategies, automate train_prefixes ===
        policy = params.get("unfreeze_policy", "last2")
        arch = params["arch"]

        # 建臆：lastN -> N
        if policy == "head":
            last_n = 0
        elif policy == "last2":
            last_n = 2
        elif policy == "last3":
            last_n = 3
        elif policy == "last4":
            last_n = 4
        elif policy == "last5":
            last_n = 5
        elif policy == "all":
            last_n = 9999
        else:
            last_n = 0  # default train head only

        # build up a temporary model and calculate prefixes, then delete it
        _m, _ = build_model(arch=arch, num_classes=DEFAULT_CONFIG.get("num_classes", 101), pretrained=True, freeze_backbone=False)
        backbone_prefixes = infer_lastN_prefixes(_m, arch, last_n if policy != "all" else 9999)
        head_prefixes = _head_prefixes_for_arch(arch)
        del _m

        if policy == "head":
            train_prefixes = head_prefixes
        elif policy == "all":
            # fintune all layers
            train_prefixes = [""]
            params["body_lr_mult"] = 1.0
        else:
            train_prefixes = backbone_prefixes + head_prefixes

        params["train_prefixes"] = train_prefixes

        # =============================
        # skip unsupported arch
        # =============================
        if not arch_supported(params["arch"]):
            print(f"[SKIP] {run_name} (arch_not_supported)")
            continue

        print("\n" + "="*100)
        print(f"Starting run: {run_name}")
        print("="*100)

        try:
            best_model_path, best_val_top1, best_val_top5, bs_used, history_png, test_top1, test_top5 = train_with_oom_backoff(
                params, base_dir, data_dir, meta_dir, num_classes
            )
            status, note = "ok", ""
        except Exception as e:
            status, note = "failed", str(e)
            best_model_path = best_val_top1 = best_val_top5 = bs_used = history_png = test_top1 = test_top5 = ""
            traceback.print_exc()
        finally:
            cuda_sanitize()

        with open(results_csv, "a", newline="") as f:
            csv.writer(f).writerow([
                time.strftime("%Y-%m-%d %H:%M:%S"),
                run_name,
                params["arch"],
                params["unfreeze_policy"],
                params["batch_size"],
                bs_used,
                params["learning_rate"],
                params["num_epochs"],
                params["optimizer_name"],
                params["scheduler_name"],
                params["warmup_epochs"],
                params["weight_decay"],
                params["pretrained"],
                params["freeze_backbone"],
                params.get("amp", True),
                params.get("grad_accum_steps", 1),
                f"{best_val_top1:.2f}" if isinstance(best_val_top1, (int, float)) else "",
                f"{best_val_top5:.2f}" if isinstance(best_val_top5, (int, float)) else "",
                f"{test_top1:.2f}" if isinstance(test_top1, (int, float)) else "",
                f"{test_top5:.2f}" if isinstance(test_top5, (int, float)) else "",
                best_model_path,
                history_png,
                status,
                note,
            ])

        print(f"Run finished: {run_name}")
        print(f"  Top-1 (best):  {best_val_top1}")
        print(f"  Top-5 (best):  {best_val_top5}")
        print(f"  Test Top-1:    {test_top1}")
        print(f"  Test Top-5:    {test_top5}")
        print(f"  best_model:    {best_model_path}")
        print("-"*100)

    print("\nAll experiments completed.")
    print(f"Results CSV: {results_csv}")


if __name__ == "__main__":
    main()