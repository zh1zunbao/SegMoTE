"""Step 2A (Frozen-Routing Diagnostic) & Step 2B (Routing-Safe CHG) experiments on ISIC2016.

Uses the exact same train/val/test splits, preprocessing, Soft Dice objective,
3-seed schedule, and original-resolution evaluation rule as outputs/chg_isic_ablation.
"""

import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from monai import transforms
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from checkpoint_utils import upgrade_legacy_state_dict
from data_loader import UniversalDataset, test_collate_fn
from dataloaders.data_utils import Normalization, PermuteTransform, Resize
from model import SegMoTE
from segment_anything import sam_model_registry
from utils import DiceLoss


SEEDS = (42, 7, 123)
BLOCK_SIZE = 717
NUM_EPOCHS = 3
LR = 0.01
IMAGE_SIZE = 512


class SimpleArgs:
    def __init__(self):
        self.image_size = IMAGE_SIZE
        self.model_type = "vit_b"
        self.sam_checkpoint = None
        self.device = "cuda:0"


def build_transform():
    return transforms.Compose([
        Resize(keys=["image", "label"], target_size=(IMAGE_SIZE, IMAGE_SIZE)),
        PermuteTransform(keys=["image"], dims=(2, 0, 1)),
        transforms.ToTensord(keys=["image", "label"]),
        Normalization(keys=["image"]),
    ])


def load_manifest_dataset(manifest_path: Path, split: str):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest[split]
    labels = list(manifest["labels"].values())
    ds = UniversalDataset(
        SimpleArgs(),
        entries,
        labels,
        build_transform(),
        manifest_path.parent,
        mask_num=None,
        test_mode=True,
        max_retry=1,
    )
    return ds


def build_model(pretrain_path: Path, device: str):
    args = SimpleArgs()
    args.device = device
    sam = sam_model_registry[args.model_type](args).to(device)
    model = SegMoTE(sam, test_mode=True, load_text_tokenizer=False).to(device)
    ckpt = torch.load(pretrain_path, map_location="cpu", weights_only=False)
    sd = upgrade_legacy_state_dict(ckpt.get("model_state_dict", ckpt))
    model_keys = set(model.state_dict().keys())
    remapped = {}
    for k, v in sd.items():
        if k not in model_keys and k.startswith("text_model.text_model."):
            k2 = "text_model." + k[len("text_model.text_model."):]
            if k2 in model_keys:
                remapped[k2] = v
                continue
        remapped[k] = v
    incompatible = model.load_state_dict(remapped, strict=False)
    bad_missing = [k for k in incompatible.missing_keys if not k.startswith("text_model.")]
    bad_unexp = [k for k in incompatible.unexpected_keys if not k.startswith("text_model.")]
    assert not bad_missing and not bad_unexp, f"Missing={bad_missing}, Unexpected={bad_unexp}"
    model.eval().requires_grad_(False)
    return model


def compute_binary_metrics(pred_logits_512: torch.Tensor, ori_label: torch.Tensor):
    # ori_label shape: [1, H_ori, W_ori] or [1, 1, H_ori, W_ori]
    if ori_label.ndim == 3:
        target = (ori_label.unsqueeze(1) > 0)
    else:
        target = (ori_label > 0)
    pred = F.interpolate(
        pred_logits_512, size=target.shape[-2:], mode="bilinear", align_corners=False
    ).sigmoid() > 0.5
    inter = torch.logical_and(pred, target).sum().item()
    pred_sum = pred.sum().item()
    targ_sum = target.sum().item()
    union = torch.logical_or(pred, target).sum().item()
    dice = (2.0 * inter / (pred_sum + targ_sum)) if (pred_sum + targ_sum) > 0 else 1.0
    iou = (inter / union) if union > 0 else 1.0
    return dice, iou


@torch.no_grad()
def precompute_split(model: SegMoTE, dataset: UniversalDataset, device: str, need_ori_label: bool = True):
    """Cache frozen FP32 image embeddings, prompts, labels, and baseline routing state on CPU."""
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2, collate_fn=test_collate_fn)
    model.mask_decoder.transformer.disable_head_gates()
    cache = []
    t0 = time.time()
    for idx, sample in enumerate(loader):
        img = sample["image"].to(device)
        image_embedding, interm_embeddings = model.image_forward(img)
        bboxes = sample["gt_prompt"]["bboxes"].to(device)
        labels = (sample["label"] > 0).float()  # [N, 1, 512, 512]
        ori_labels = sample["ori_label"] if need_ori_label else None
        image_id = Path(sample["image_root"][0]).stem

        # Record baseline routing per mask instance (ISIC always has 1 instance per image)
        base_moe_indices = []
        base_gates_tokens = []
        base_metrics = []
        for i in range(len(labels)):
            sl = slice(i, i + 1)
            outputs, _, moe_idx = model.forward_decoder(
                image_embedding,
                {"bboxes": bboxes[sl]},
                interm_embeddings=interm_embeddings,
                test_mode=True,
            )
            gates_tok = [
                layer.last_gates_token.detach().cpu().clone()
                for layer in model.mask_decoder.transformer.layers
            ]
            base_moe_indices.append(moe_idx.detach().cpu().clone())
            base_gates_tokens.append(gates_tok)
            if need_ori_label:
                dice, iou = compute_binary_metrics(outputs["masks"].detach().cpu(), ori_labels[sl])
                base_metrics.append((dice, iou))

        cache.append({
            "image_id": image_id,
            "image_embedding": image_embedding.detach().cpu().clone(),
            "interm_embeddings": interm_embeddings.detach().cpu().clone(),
            "bboxes": bboxes.detach().cpu().clone(),
            "labels": labels.cpu().clone(),
            "ori_labels": ori_labels.cpu().clone() if need_ori_label else None,
            "base_moe_indices": base_moe_indices,
            "base_gates_tokens": base_gates_tokens,
            "base_metrics": base_metrics,
        })
        if (idx + 1) % 500 == 0 or (idx + 1) == len(dataset):
            print(f"  cached {idx + 1}/{len(dataset)} ({time.time() - t0:.1f}s)", flush=True)
    return cache


@torch.no_grad()
def evaluate_cached(
    model: SegMoTE,
    cache,
    device: str,
    lock_mode: str = "free",
    collect_oracle: bool = False,
):
    """Evaluate current model gates on cached split.

    lock_mode:
      - 'free': normal SegMoTE routing
      - 'lock_moe_idx': lock only final expert selection moe_idx to baseline
      - 'lock_full': lock both per-layer SparseDispatcher gates_token and final moe_idx to baseline
    """
    per_image = []
    dices, ious = [], []
    oracle_dices = []
    route_changes = 0
    for item in cache:
        img_emb = item["image_embedding"].to(device)
        interm = item["interm_embeddings"].to(device)
        bboxes = item["bboxes"].to(device)
        ori_labels = item["ori_labels"]

        for i in range(len(item["labels"])):
            sl = slice(i, i + 1)
            fixed_moe = item["base_moe_indices"][i] if lock_mode in ("lock_moe_idx", "lock_full") else None
            fixed_gt = item["base_gates_tokens"][i] if lock_mode == "lock_full" else None
            outputs, _, moe_idx = model.forward_decoder(
                img_emb,
                {"bboxes": bboxes[sl]},
                interm_embeddings=interm,
                test_mode=True,
                fixed_moe_idx=fixed_moe,
                fixed_gates_token=fixed_gt,
                return_expert_logits=collect_oracle,
            )
            dice, iou = compute_binary_metrics(outputs["masks"].detach().cpu(), ori_labels[sl])
            routed = int(moe_idx.item())
            base_routed = int(item["base_moe_indices"][i].item())
            if routed != base_routed:
                route_changes += 1
            dices.append(dice)
            ious.append(iou)
            row = {
                "image_id": item["image_id"],
                "dice": dice,
                "iou": iou,
                "routed_expert_index": routed,
                "baseline_expert_index": base_routed,
                "route_changed": routed != base_routed,
            }
            if collect_oracle:
                exp_logits = outputs["expert_logits"].detach().cpu()  # [1, 4, 128, 128]
                exp_dices = []
                for e in range(exp_logits.shape[1]):
                    m512 = F.interpolate(
                        exp_logits[:, e:e + 1], size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False
                    )
                    ed, _ = compute_binary_metrics(m512, ori_labels[sl])
                    exp_dices.append(ed)
                row["expert_dices"] = exp_dices
                row["oracle_dice"] = max(exp_dices)
                oracle_dices.append(max(exp_dices))
            per_image.append(row)

    summary = {
        "dice": float(np.mean(dices)),
        "iou": float(np.mean(ious)),
        "route_changes": int(route_changes),
    }
    if collect_oracle:
        summary["oracle_dice"] = float(np.mean(oracle_dices))
    return summary, per_image


def paired_bootstrap_ci(vals_a, vals_b, n_boot=10000, seed=42):
    """Paired bootstrap CI for (a - b) in percentage points."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    diff = (a - b) * 100.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "delta_pp": float(diff.mean()),
        "ci95_pp": [float(lo), float(hi)],
        "better": int((diff > 0).sum()),
        "worse": int((diff < 0).sum()),
        "equal": int((diff == 0).sum()),
    }


def hard_easy_breakdown(per_image, base_dices):
    hard, easy = [], []
    same_r, diff_r = [], []
    for row, bd in zip(per_image, base_dices):
        delta = (row["dice"] - bd) * 100.0
        (hard if bd < 0.85 else easy).append(delta)
        (diff_r if row["route_changed"] else same_r).append(delta)
    return {
        "hard_lt_0.85": {
            "n": len(hard),
            "mean_delta_pp": float(np.mean(hard)) if hard else 0.0,
            "better": int(sum(x > 0 for x in hard)),
        },
        "easy_ge_0.85": {
            "n": len(easy),
            "mean_delta_pp": float(np.mean(easy)) if easy else 0.0,
            "better": int(sum(x > 0 for x in easy)),
        },
        "same_route": {
            "n": len(same_r),
            "mean_delta_pp": float(np.mean(same_r)) if same_r else 0.0,
            "sum_delta_pp": float(np.sum(same_r)),
        },
        "diff_route": {
            "n": len(diff_r),
            "mean_delta_pp": float(np.mean(diff_r)) if diff_r else 0.0,
            "sum_delta_pp": float(np.sum(diff_r)),
        },
    }


def make_block_order(pool_size: int, num_blocks: int, block_size: int, seed: int):
    """Generate deterministic non-overlapping blocks of size `block_size` over the pool."""
    rng = random.Random(seed)
    order = []
    indices = []
    while len(indices) < num_blocks * block_size:
        perm = list(range(pool_size))
        rng.shuffle(perm)
        indices.extend(perm)
    for b in range(num_blocks):
        order.append(indices[b * block_size:(b + 1) * block_size])
    return order


def get_named_gates(model: SegMoTE):
    return {name: p for name, p in model.named_parameters() if p.requires_grad}


def snapshot_gates(named_gates):
    return {name: p.detach().cpu().clone() for name, p in named_gates.items()}


def train_block(model, train_cache, indices, loss_fn, gates, optimizer, device, lock_mode="free"):
    total = 0.0
    for idx in indices:
        item = train_cache[idx]
        optimizer.zero_grad(set_to_none=True)
        img_emb = item["image_embedding"].to(device)
        interm = item["interm_embeddings"].to(device)
        bboxes = item["bboxes"].to(device)
        labels = item["labels"].to(device)

        n_inst = len(labels)
        for i in range(n_inst):
            sl = slice(i, i + 1)
            fixed_moe = item["base_moe_indices"][i] if lock_mode in ("lock_moe_idx", "lock_full") else None
            fixed_gt = item["base_gates_tokens"][i] if lock_mode == "lock_full" else None
            outputs, _, _ = model.forward_decoder(
                img_emb,
                {"bboxes": bboxes[sl]},
                interm_embeddings=interm,
                test_mode=True,
                fixed_moe_idx=fixed_moe,
                fixed_gates_token=fixed_gt,
            )
            loss = loss_fn(outputs["masks"], labels[sl]) / n_inst
            total += loss.item()
            loss.backward()
        optimizer.step()
        with torch.no_grad():
            for g in gates:
                g.clamp_(0.0, 1.0)
    return total / len(indices)


def fit_chg_variant(
    model: SegMoTE,
    scope: str,
    lock_mode: str,
    seed: int,
    train_cache,
    val_cache,
    device: str,
    lr: float = LR,
):
    model.mask_decoder.transformer.disable_head_gates()
    model.mask_decoder.transformer.enable_head_gates(scope=scope)
    named_gates = get_named_gates(model)
    gates = tuple(named_gates.values())
    n_params = sum(g.numel() for g in gates)

    loss_fn = DiceLoss()
    blocks = make_block_order(len(train_cache), 1 + NUM_EPOCHS, BLOCK_SIZE, seed)

    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(gates, lr=lr)
    warmup_loss = train_block(model, train_cache, blocks[0], loss_fn, gates, optimizer, device, lock_mode=lock_mode)

    # Reset Adam after warmup (matching chg_isic_ablation)
    optimizer = torch.optim.Adam(gates, lr=lr)
    best_val_dice = -1.0
    best_state = None
    best_epoch = 0
    history = []

    for ep in range(NUM_EPOCHS):
        tr_loss = train_block(model, train_cache, blocks[ep + 1], loss_fn, gates, optimizer, device, lock_mode=lock_mode)
        val_summary, _ = evaluate_cached(model, val_cache, device, lock_mode=lock_mode)
        gate_mean = float(torch.cat([g.detach().cpu() for g in gates]).mean().item())
        rec = {
            "epoch": ep + 1,
            "train_dice_loss": tr_loss,
            "val_dice": val_summary["dice"],
            "val_iou": val_summary["iou"],
            "val_route_changes": val_summary["route_changes"],
            "gate_mean": gate_mean,
        }
        history.append(rec)
        if val_summary["dice"] > best_val_dice:
            best_val_dice = val_summary["dice"]
            best_state = snapshot_gates(named_gates)
            best_epoch = ep + 1

    model.load_state_dict(best_state, strict=False)
    gate_values = {k: [round(float(x), 4) for x in v.tolist()] for k, v in best_state.items()}
    return {
        "scope": scope,
        "lock_mode": lock_mode,
        "seed": seed,
        "num_params": n_params,
        "warmup_loss": warmup_loss,
        "best_epoch": best_epoch,
        "best_val_dice": best_val_dice,
        "history": history,
        "gate_values": gate_values,
        "state_dict": best_state,
    }


def main():
    device = "cuda:0"
    torch.set_num_threads(4)
    out_dir = REPO / "outputs" / "chg_2a_2b"
    out_dir.mkdir(parents=True, exist_ok=True)

    pretrain_path = REPO.parent / "SegMoTE-assets" / "checkpoints" / "segmote.pth"
    train_manifest = REPO / "outputs" / "chg_isic_expanded" / "data" / "ISIC_combined" / "dataset.json"
    test_manifest = REPO.parent / "SegMoTE-assets" / "dataset" / "ISIC2016" / "dataset.json"
    ablation_json = REPO / "outputs" / "chg_isic_ablation" / "results.json"

    print("Loading SegMoTE model...", flush=True)
    model = build_model(pretrain_path, device)

    print("Precomputing ISIC2016 test cache (379 images)...", flush=True)
    test_ds = load_manifest_dataset(test_manifest, "test")
    test_cache = precompute_split(model, test_ds, device, need_ori_label=True)

    # Verify baseline matches chg_isic_ablation
    base_summary, base_per_image = evaluate_cached(model, test_cache, device, lock_mode="free", collect_oracle=True)
    base_dices = [r["dice"] for r in base_per_image]
    base_ious = [r["iou"] for r in base_per_image]
    print(
        f"[VERIFY] Baseline test Dice={base_summary['dice']:.6f} IoU={base_summary['iou']:.6f} "
        f"Oracle-4 Dice={base_summary['oracle_dice']:.6f}",
        flush=True,
    )

    # Verify identity with post_router_16 all-ones
    model.mask_decoder.transformer.enable_head_gates(scope="post_router_16")
    post16_ones_summary, _ = evaluate_cached(model, test_cache[:5], device, lock_mode="free")
    model.mask_decoder.transformer.disable_head_gates()
    orig5_summary, _ = evaluate_cached(model, test_cache[:5], device, lock_mode="free")
    assert abs(post16_ones_summary["dice"] - orig5_summary["dice"]) < 1e-12, "Identity check failed!"
    print("[VERIFY] All-ones post_router_16 identity check passed.", flush=True)

    # =========================================================================
    # PART 1: Experiment 2A — Diagnostic on existing saved 16-head t2i gates
    # =========================================================================
    print("\n=== PART 1: Experiment 2A (Frozen-Routing Diagnostic on Existing Ablation Gates) ===", flush=True)
    ablation = json.loads(ablation_json.read_text(encoding="utf-8"))
    saved_runs = {
        "focal0_noMSE_seed42": ablation["training"]["experiments"]["focal0_noMSE_lr0.01_reg0.0"]["selected_gate_values"],
        "focal0_noMSE_seed7": ablation["training"]["dice_only_repeats"]["focal0_noMSE_lr0.01_reg0.0_seed7"]["selected_gate_values"],
        "focal0_noMSE_seed123": ablation["training"]["dice_only_repeats"]["focal0_noMSE_lr0.01_reg0.0_seed123"]["selected_gate_values"],
        "focal5_noMSE_seed42": ablation["training"]["experiments"]["focal5_noMSE_lr0.01_reg0.0"]["selected_gate_values"],
        "full_lr0.01_reg0.1": ablation["training"]["experiments"]["full_lr0.01_reg0.1"]["selected_gate_values"],
    }

    part2a_results = {}
    model.mask_decoder.transformer.disable_head_gates()
    model.mask_decoder.transformer.enable_head_gates(scope="t2i")
    for run_name, gate_dict in saved_runs.items():
        state = {k: torch.tensor(v, dtype=torch.float32) for k, v in gate_dict.items()}
        model.load_state_dict(state, strict=False)
        res_run = {}
        free_dices = None
        for lock_mode in ("free", "lock_moe_idx", "lock_full"):
            summ, per_img = evaluate_cached(
                model, test_cache, device, lock_mode=lock_mode, collect_oracle=(lock_mode == "free")
            )
            cur_dices = [r["dice"] for r in per_img]
            cur_ious = [r["iou"] for r in per_img]
            entry = {
                **summ,
                "vs_baseline_dice": paired_bootstrap_ci(cur_dices, base_dices),
                "vs_baseline_iou": paired_bootstrap_ci(cur_ious, base_ious),
                "breakdown": hard_easy_breakdown(per_img, base_dices),
            }
            if lock_mode == "free":
                free_dices = cur_dices
            else:
                entry["vs_free_dice"] = paired_bootstrap_ci(cur_dices, free_dices)
            res_run[lock_mode] = entry
        part2a_results[run_name] = res_run
        print(
            f"  {run_name:22s} | free: {res_run['free']['dice']:.6f} (rc={res_run['free']['route_changes']:3d}, "
            f"oracle={res_run['free']['oracle_dice']:.6f}) | "
            f"lock_moe: {res_run['lock_moe_idx']['dice']:.6f} ({res_run['lock_moe_idx']['vs_free_dice']['delta_pp']:+.3f} pp vs free) | "
            f"lock_full: {res_run['lock_full']['dice']:.6f} ({res_run['lock_full']['vs_free_dice']['delta_pp']:+.3f} pp vs free)",
            flush=True,
        )

    # =========================================================================
    # PART 2: Precompute train/val caches and train 2A-train & 2B variants
    # =========================================================================
    print("\nPrecomputing ISIC_combined validation (179) and training (2311) caches...", flush=True)
    val_ds = load_manifest_dataset(train_manifest, "validation")
    train_ds = load_manifest_dataset(train_manifest, "training")
    val_cache = precompute_split(model, val_ds, device, need_ori_label=True)
    train_cache = precompute_split(model, train_ds, device, need_ori_label=False)

    base_val_dice = float(np.mean([m[0] for item in val_cache for m in item["base_metrics"]]))
    base_val_iou = float(np.mean([m[1] for item in val_cache for m in item["base_metrics"]]))
    print(f"[VERIFY] Baseline val Dice={base_val_dice:.6f} IoU={base_val_iou:.6f}", flush=True)

    print("\n=== PART 2: Training & Evaluating 2A-train & 2B Variants (3 seeds: 42, 7, 123) ===", flush=True)
    configs = [
        ("orig_t2i_16_free", "t2i", "free"),
        ("2A_t2i_16_lock_moe", "t2i", "lock_moe_idx"),
        ("2A_t2i_16_lock_full", "t2i", "lock_full"),
        ("2B_post_router_16", "post_router_16", "free"),
        ("2B_post_router_24", "post_router_24", "free"),
        ("2B_decoder_all_56_free", "decoder_all_56", "free"),
        ("2B_decoder_all_56_lock_full", "decoder_all_56", "lock_full"),
    ]

    part2b_results = {}
    saved_checkpoints = {}

    for cfg_name, scope, lock_mode in configs:
        print(f"\n--- Config: {cfg_name} (scope={scope}, lock_mode={lock_mode}) ---", flush=True)
        seed_runs = {}
        seed_test_dices = []
        seed_test_ious = []
        seed_val_dices = []
        for seed in SEEDS:
            t0 = time.time()
            fit = fit_chg_variant(model, scope, lock_mode, seed, train_cache, val_cache, device, lr=LR)
            test_summ, test_per_img = evaluate_cached(
                model, test_cache, device, lock_mode=lock_mode, collect_oracle=True
            )
            cur_dices = [r["dice"] for r in test_per_img]
            cur_ious = [r["iou"] for r in test_per_img]
            vs_base_d = paired_bootstrap_ci(cur_dices, base_dices)
            vs_base_i = paired_bootstrap_ci(cur_ious, base_ious)
            bd = hard_easy_breakdown(test_per_img, base_dices)

            saved_checkpoints[f"{cfg_name}_seed{seed}"] = fit.pop("state_dict")
            seed_runs[f"seed{seed}"] = {
                "train": fit,
                "test": {
                    **test_summ,
                    "vs_baseline_dice": vs_base_d,
                    "vs_baseline_iou": vs_base_i,
                    "breakdown": bd,
                },
            }
            seed_test_dices.append(test_summ["dice"])
            seed_test_ious.append(test_summ["iou"])
            seed_val_dices.append(fit["best_val_dice"])
            print(
                f"  seed={seed:3d} ({time.time() - t0:.1f}s) | ep={fit['best_epoch']} "
                f"val={fit['best_val_dice']:.6f} | test Dice={test_summ['dice']:.6f} "
                f"({vs_base_d['delta_pp']:+.3f} pp, CI [{vs_base_d['ci95_pp'][0]:+.3f}, {vs_base_d['ci95_pp'][1]:+.3f}]) "
                f"IoU={test_summ['iou']:.6f} rc={test_summ['route_changes']:3d} "
                f"hard={bd['hard_lt_0.85']['mean_delta_pp']:+.2f}pp easy={bd['easy_ge_0.85']['mean_delta_pp']:+.3f}pp",
                flush=True,
            )

        agg = {
            "num_params": seed_runs["seed42"]["train"]["num_params"],
            "val_dice_mean": float(np.mean(seed_val_dices)),
            "val_dice_std": float(np.std(seed_val_dices)),
            "test_dice_mean": float(np.mean(seed_test_dices)),
            "test_dice_std": float(np.std(seed_test_dices)),
            "test_dice_delta_vs_base_pp": float((np.mean(seed_test_dices) - base_summary["dice"]) * 100.0),
            "test_iou_mean": float(np.mean(seed_test_ious)),
            "test_iou_std": float(np.std(seed_test_ious)),
            "test_iou_delta_vs_base_pp": float((np.mean(seed_test_ious) - base_summary["iou"]) * 100.0),
        }
        print(
            f"  >> 3-SEED MEAN: val={agg['val_dice_mean']:.6f}±{agg['val_dice_std']:.6f} | "
            f"test Dice={agg['test_dice_mean']:.6f}±{agg['test_dice_std']:.6f} "
            f"({agg['test_dice_delta_vs_base_pp']:+.3f} pp) | "
            f"IoU={agg['test_iou_mean']:.6f}±{agg['test_iou_std']:.6f} "
            f"({agg['test_iou_delta_vs_base_pp']:+.3f} pp)",
            flush=True,
        )
        part2b_results[cfg_name] = {"aggregate": agg, "seeds": seed_runs}

    report = {
        "baseline": {
            "val": {"dice": base_val_dice, "iou": base_val_iou},
            "test": base_summary,
        },
        "part_2a_diagnostic_on_saved_gates": part2a_results,
        "part_2b_trained_variants": part2b_results,
    }
    (out_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    torch.save(saved_checkpoints, out_dir / "gates.pth")
    print(f"\nSaved complete 2A & 2B results to {out_dir / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
