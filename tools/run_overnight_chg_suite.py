"""Overnight CHG Research Suite on SegMoTE (ISIC Dermoscopy + CHAOS MRI Liver).

Covers:
  - Startup self-checks: exact all-ones identity (0.0 diff) & full gradient flow to 144+56 heads
  - Suite A: Decoder-only Advanced CHG (2B post-router, 2C soft-routing, 3A per-expert, 3B dynamic)
             on BOTH ISIC2016 and CHAOS_MRI_liver (patient-level held-out test split)
  - Suite B: Full-Model CHG including ViT-B Image Encoder (144 heads) + Decoder (56 heads) = 200 heads!
             - B1: ISIC-only (enc_144, full_200, plus G+/G- causal classification)
             - B2: CHAOS-MRI-only (enc_144, full_200, plus G+/G- causal classification)
             - B3: Cross-Modality Conflict Test (ISIC static -> CHAOS, CHAOS static -> ISIC, head correlation)
             - B4: Unified Multimodal Joint CHG (joint_static_200 vs joint_dynamic_200)
             - Multi-prompt evaluation on BOTH modalities: gt_bbox, noisy_bbox (±15%), point_1
  - Suite C: CHG x GUIDER Synergy & Calibration/Reliability Metrics
             (hard_router vs dirichlet_raw vs calibrated_soft vs uncertainty_gated_fallback;
              Dice, IoU, Paired Bootstrap 95% CI, ECE, Brier, Failure-Detection AUROC)

Results are saved incrementally after each suite to outputs/overnight_chg_suite/results.json.
"""

import ast
import json
import math
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import sparse
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import resize as tv_resize

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from checkpoint_utils import upgrade_legacy_state_dict
from model import SegMoTE
from segment_anything import sam_model_registry


IMAGE_SIZE = 512
PIXEL_MEAN = torch.tensor([123.675, 116.28, 103.53], dtype=torch.float32).view(1, 3, 1, 1)
PIXEL_STD = torch.tensor([58.395, 57.12, 57.375], dtype=torch.float32).view(1, 3, 1, 1)


class SimpleArgs:
    def __init__(self, device="cuda:0"):
        self.image_size = IMAGE_SIZE
        self.model_type = "vit_b"
        self.sam_checkpoint = None
        self.device = device


def build_model(pretrain_path: Path, device: str) -> SegMoTE:
    args = SimpleArgs(device=device)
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


def _load_one_sample(args_tuple):
    idx, entry, base_dir, keep_ori_label = args_tuple
    img_path = Path(entry["image"])
    if not img_path.is_absolute():
        img_path = base_dir / img_path
    lbl_path = Path(entry["label"])
    if not lbl_path.is_absolute():
        lbl_path = base_dir / lbl_path

    with Image.open(img_path) as im:
        im_rgb = im.convert("RGB")
        im_512 = tv_resize(im_rgb, [IMAGE_SIZE, IMAGE_SIZE], interpolation=InterpolationMode.NEAREST)
        img_u8 = np.array(im_512, dtype=np.uint8).transpose(2, 0, 1)  # [3, 512, 512]

    gt_shape = ast.literal_eval(str(lbl_path).split(".")[-2])
    lbl_arr = sparse.load_npz(lbl_path).toarray().reshape(gt_shape)  # [C, H, W, 1]
    # Take first non-empty channel (binary foreground datasets: ISIC & CHAOS liver)
    mask_ori = (lbl_arr[0, ..., 0] > 0).astype(np.uint8)
    pil_lbl = Image.fromarray(mask_ori * 255)
    lbl_512 = (np.array(tv_resize(pil_lbl, [IMAGE_SIZE, IMAGE_SIZE], interpolation=InterpolationMode.NEAREST)) > 0).astype(np.uint8)

    ys, xs = np.nonzero(lbl_512)
    if len(ys) == 0:
        return None
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    gt_bbox = np.array([x0, y0, x1, y1], dtype=np.float32)

    # Deterministic noisy bbox (±15% box width/height jitter)
    rng = np.random.default_rng(10000 + idx)
    bw = max(x1 - x0, 10.0)
    bh = max(y1 - y0, 10.0)
    nx0 = float(np.clip(x0 + rng.uniform(-0.15, 0.15) * bw, 0.0, IMAGE_SIZE - 2.0))
    ny0 = float(np.clip(y0 + rng.uniform(-0.15, 0.15) * bh, 0.0, IMAGE_SIZE - 2.0))
    nx1 = float(np.clip(x1 + rng.uniform(-0.15, 0.15) * bw, nx0 + 1.0, IMAGE_SIZE - 1.0))
    ny1 = float(np.clip(y1 + rng.uniform(-0.15, 0.15) * bh, ny0 + 1.0, IMAGE_SIZE - 1.0))
    noisy_bbox = np.array([nx0, ny0, nx1, ny1], dtype=np.float32)

    # Deterministic 1-point foreground prompt: foreground pixel closest to centroid
    cx, cy = float(xs.mean()), float(ys.mean())
    d2 = (xs - cx) ** 2 + (ys - cy) ** 2
    best_i = int(np.argmin(d2))
    point_coord = np.array([[float(xs[best_i]), float(ys[best_i])]], dtype=np.float32)

    return {
        "image_id": img_path.stem,
        "img_u8": torch.from_numpy(img_u8),  # uint8 [3, 512, 512]
        "mask_512": torch.from_numpy(lbl_512).unsqueeze(0),  # uint8 [1, 512, 512]
        "ori_mask": torch.from_numpy(mask_ori) if keep_ori_label else None,  # uint8 [H, W]
        "gt_bbox": torch.from_numpy(gt_bbox),  # [4]
        "noisy_bbox": torch.from_numpy(noisy_bbox),  # [4]
        "point_coord": torch.from_numpy(point_coord),  # [1, 2]
        "meta": {k: v for k, v in entry.items() if k not in ("image", "label")},
    }


def load_samples_fast(entries, base_dir: Path, keep_ori_label: bool = True, max_workers: int = 8):
    t0 = time.time()
    tasks = [(i, e, base_dir, keep_ori_label) for i, e in enumerate(entries)]
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        loaded = [x for x in pool.map(_load_one_sample, tasks) if x is not None]
    print(f"  loaded {len(loaded)}/{len(entries)} samples from {base_dir.name} in {time.time() - t0:.1f}s", flush=True)
    return loaded


def normalize_batch(imgs_u8: torch.Tensor, device: str) -> torch.Tensor:
    x = imgs_u8.to(device=device, dtype=torch.float32)
    return (x - PIXEL_MEAN.to(device)) / PIXEL_STD.to(device)


@torch.no_grad()
def attach_frozen_embeddings(model: SegMoTE, samples, device: str, batch_size: int = 8):
    """Precompute frozen image embeddings (FP32 on CPU) for ultra-fast decoder experiments."""
    model.image_encoder.disable_head_gates()
    model.mask_decoder.transformer.disable_head_gates()
    t0 = time.time()
    for start in range(0, len(samples), batch_size):
        batch = samples[start:start + batch_size]
        imgs = normalize_batch(torch.stack([s["img_u8"] for s in batch]), device)
        img_emb, interm = model.image_forward(imgs)
        img_emb_cpu = img_emb.detach().cpu()
        interm_cpu = interm.detach().cpu()
        for j, s in enumerate(batch):
            s["img_emb"] = img_emb_cpu[j]
            s["interm"] = interm_cpu[j]
    print(f"  precomputed embeddings for {len(samples)} samples in {time.time() - t0:.1f}s", flush=True)


def make_prompt_dict(batch, prompt_type: str, device: str):
    if prompt_type == "gt_bbox":
        return {"bboxes": torch.stack([s["gt_bbox"] for s in batch]).to(device)}
    elif prompt_type == "noisy_bbox":
        return {"bboxes": torch.stack([s["noisy_bbox"] for s in batch]).to(device)}
    elif prompt_type == "point_1":
        coords = torch.stack([s["point_coord"] for s in batch]).to(device)  # [B, 1, 2]
        labels = torch.ones((len(batch), 1), dtype=torch.long, device=device)
        return {"point_coords": coords, "point_labels": labels}
    else:
        raise ValueError(f"Unknown prompt_type: {prompt_type}")


def per_image_dice_loss(pred_logits: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    p = torch.sigmoid(pred_logits)
    inter = (p * target).sum(dim=(1, 2, 3))
    union = p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return (1.0 - (2.0 * inter + smooth) / (union + smooth)).mean()


def compute_dice_iou(pred_logits_1: torch.Tensor, ori_mask_u8: torch.Tensor):
    target = ori_mask_u8 > 0
    pred = F.interpolate(
        pred_logits_1, size=target.shape[-2:], mode="bilinear", align_corners=False
    )[0, 0].sigmoid() > 0.5
    inter = torch.logical_and(pred, target).sum().item()
    ps = pred.sum().item()
    ts = target.sum().item()
    union = torch.logical_or(pred, target).sum().item()
    dice = (2.0 * inter / (ps + ts)) if (ps + ts) > 0 else 1.0
    iou = (inter / union) if union > 0 else 1.0
    return dice, iou


def compute_binary_ece_brier(probs_list, targets_list, n_bins=15):
    """Compute pixel-level ECE and Brier score averaged across images (on 128x128 decoder grid)."""
    eces, briers = [], []
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    for p, t in zip(probs_list, targets_list):
        p_flat = p.reshape(-1).astype(np.float64)
        t_flat = t.reshape(-1).astype(np.float64)
        briers.append(float(np.mean((p_flat - t_flat) ** 2)))
        ece = 0.0
        n = len(p_flat)
        for bi in range(n_bins):
            lo, hi = bin_edges[bi], bin_edges[bi + 1]
            mask = (p_flat >= lo) & (p_flat <= hi if bi == n_bins - 1 else p_flat < hi)
            cnt = int(mask.sum())
            if cnt > 0:
                ece += (cnt / n) * abs(float(p_flat[mask].mean()) - float(t_flat[mask].mean()))
        eces.append(ece)
    return float(np.mean(eces)), float(np.mean(briers))


def compute_auroc(scores, labels):
    """Simple exact Mann-Whitney AUROC without sklearn dependency."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Pairwise comparisons
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / (len(pos) * len(neg)))


def paired_bootstrap_ci(vals_a, vals_b, n_boot=10000, seed=42):
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    diff = (a - b) * 100.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    lo, hi = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])
    return {
        "delta_pp": float(diff.mean()),
        "ci95_pp": [float(lo), float(hi)],
        "better": int((diff > 0).sum()),
        "worse": int((diff < 0).sum()),
    }


@torch.no_grad()
def evaluate_model(
    model: SegMoTE,
    samples,
    device: str,
    prompt_type: str = "gt_bbox",
    use_cached_emb: bool = True,
    soft_routing_temp=None,
    collect_guider: bool = False,
    batch_size: int = 8,
):
    dices, ious, routes = [], [], []
    guider_cache = [] if collect_guider else None

    for start in range(0, len(samples), batch_size):
        batch = samples[start:start + batch_size]
        prompt = make_prompt_dict(batch, prompt_type, device)
        if use_cached_emb:
            img_emb = torch.stack([s["img_emb"] for s in batch]).to(device)
            interm = torch.stack([s["interm"] for s in batch]).to(device)
        else:
            imgs = normalize_batch(torch.stack([s["img_u8"] for s in batch]), device)
            img_emb, interm = model.image_forward(imgs)

        outputs, _, moe_idx = model.forward_decoder(
            img_emb,
            prompt,
            interm_embeddings=interm,
            test_mode=True,
            return_expert_logits=collect_guider,
            soft_routing_temp=soft_routing_temp,
        )
        masks_cpu = outputs["masks"].detach().cpu()
        moe_cpu = moe_idx.detach().cpu().tolist()
        exp_cpu = outputs["expert_logits"].detach().cpu() if collect_guider else None
        scores_cpu = outputs["token_scores"].detach().cpu() if collect_guider else None

        for j, s in enumerate(batch):
            d, iou = compute_dice_iou(masks_cpu[j:j + 1], s["ori_mask"])
            dices.append(d)
            ious.append(iou)
            routes.append(int(moe_cpu[j]))
            if collect_guider:
                guider_cache.append({
                    "image_id": s["image_id"],
                    "expert_logits": exp_cpu[j],  # [4, 128, 128]
                    "token_scores": scores_cpu[j],  # [4]
                    "moe_idx": int(moe_cpu[j]),
                    "ori_mask": s["ori_mask"],
                    "mask_512": s["mask_512"],
                })

    summary = {
        "dice": float(np.mean(dices)),
        "iou": float(np.mean(ious)),
        "per_image_dice": dices,
        "per_image_iou": ious,
        "routes": routes,
    }
    return summary, guider_cache


def evaluate_guider_rules(val_gcache, test_gcache):
    """Evaluate downstream GUIDER/Dirichlet decision rules on top of a model's 4 experts."""
    def _eval_rule(gcache, mode, temp=0.05, threshold=0.0):
        dices, ious = [], []
        probs_128, targets_128, unc_img = [], [], []
        fallback_count = 0
        for item in gcache:
            exp_logits = item["expert_logits"].float()  # [4, 128, 128]
            exp_probs = exp_logits.sigmoid()  # [4, 128, 128]
            scores = item["token_scores"].float()  # [4]
            routed = item["moe_idx"]

            # Epistemic disagreement across 4 experts (mean pixelwise variance over active ROI)
            mean_p = exp_probs.mean(dim=0)  # [128, 128]
            var_map = ((exp_probs - mean_p.unsqueeze(0)) ** 2).mean(dim=0)  # [128, 128]
            active = (mean_p > 0.05) & (mean_p < 0.95)
            epistemic = float(var_map[active].mean().item()) if active.sum() > 10 else float(var_map.mean().item())
            unc_img.append(epistemic)

            if mode == "hard_router":
                p128 = exp_probs[routed]
                logits128 = exp_logits[routed:routed + 1]
            elif mode == "dirichlet_raw":
                alpha = 1.0 + F.softplus(scores)
                w = alpha / alpha.sum()
                p128 = (w.view(4, 1, 1) * exp_probs).sum(dim=0)
                logits128 = torch.logit(p128.clamp(1e-6, 1 - 1e-6)).unsqueeze(0)
            elif mode == "dirichlet_calibrated":
                z = (scores - scores.mean()) / float(temp)
                alpha = 1.0 + F.softplus(z)
                w = alpha / alpha.sum()
                p128 = (w.view(4, 1, 1) * exp_probs).sum(dim=0)
                logits128 = torch.logit(p128.clamp(1e-6, 1 - 1e-6)).unsqueeze(0)
            elif mode == "uncertainty_gated_fallback":
                if epistemic > threshold:
                    fallback_count += 1
                    p128 = mean_p
                    logits128 = torch.logit(p128.clamp(1e-6, 1 - 1e-6)).unsqueeze(0)
                else:
                    p128 = exp_probs[routed]
                    logits128 = exp_logits[routed:routed + 1]
            else:
                raise ValueError(mode)

            m512 = F.interpolate(logits128.unsqueeze(0), size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
            d, iou = compute_dice_iou(m512, item["ori_mask"])
            dices.append(d)
            ious.append(iou)
            probs_128.append(p128.numpy())
            t128 = F.interpolate(item["mask_512"].float().unsqueeze(0), size=(128, 128), mode="nearest")[0, 0].numpy()
            targets_128.append(t128)

        ece, brier = compute_binary_ece_brier(probs_128, targets_128)
        # Failure detection AUROC: define failure as bottom 15% Dice (or Dice < 0.85)
        d_arr = np.asarray(dices)
        fail_thr = min(0.85, float(np.percentile(d_arr, 20)))
        fail_labels = (d_arr < fail_thr).astype(np.int64)
        auroc = compute_auroc(unc_img, fail_labels)
        return {
            "dice": float(np.mean(dices)),
            "iou": float(np.mean(ious)),
            "ece": ece,
            "brier": brier,
            "failure_auroc": auroc,
            "fallback_count": fallback_count,
            "per_image_dice": dices,
        }

    # Tune calibrated temp and uncertainty threshold strictly on val_gcache
    best_temp, best_t_dice = 0.02, -1.0
    for temp in (0.005, 0.01, 0.02, 0.05, 0.1):
        r = _eval_rule(val_gcache, "dirichlet_calibrated", temp=temp)
        if r["dice"] > best_t_dice:
            best_t_dice = r["dice"]
            best_temp = temp

    # Candidate epistemic thresholds from validation quantiles
    val_hard = _eval_rule(val_gcache, "hard_router")
    val_uncs = []
    for item in val_gcache:
        ep = item["expert_logits"].float().sigmoid()
        mp = ep.mean(dim=0)
        vm = ((ep - mp.unsqueeze(0)) ** 2).mean(dim=0)
        act = (mp > 0.05) & (mp < 0.95)
        val_uncs.append(float(vm[act].mean().item()) if act.sum() > 10 else float(vm.mean().item()))
    cand_thrs = [0.0] + [float(np.quantile(val_uncs, q)) for q in (0.25, 0.5, 0.65, 0.75, 0.85, 0.9, 0.95)]
    best_thr, best_fb_dice = 0.0, -1.0
    for thr in cand_thrs:
        r = _eval_rule(val_gcache, "uncertainty_gated_fallback", threshold=thr)
        if r["dice"] > best_fb_dice:
            best_fb_dice = r["dice"]
            best_thr = thr

    hard_res = _eval_rule(test_gcache, "hard_router")
    raw_res = _eval_rule(test_gcache, "dirichlet_raw")
    cal_res = _eval_rule(test_gcache, "dirichlet_calibrated", temp=best_temp)
    fb_res = _eval_rule(test_gcache, "uncertainty_gated_fallback", threshold=best_thr)

    out = {}
    for name, res in (
        ("hard_router", hard_res),
        ("dirichlet_raw", raw_res),
        ("dirichlet_calibrated", cal_res),
        ("uncertainty_gated_fallback", fb_res),
    ):
        entry = {k: v for k, v in res.items() if k != "per_image_dice"}
        if name != "hard_router":
            entry["vs_hard_dice"] = paired_bootstrap_ci(res["per_image_dice"], hard_res["per_image_dice"])
        if name == "dirichlet_calibrated":
            entry["selected_temp"] = best_temp
        if name == "uncertainty_gated_fallback":
            entry["selected_threshold"] = best_thr
        out[name] = entry
    return out


def reset_all_gates(model: SegMoTE):
    model.image_encoder.disable_head_gates()
    model.mask_decoder.transformer.disable_head_gates()
    model.eval().requires_grad_(False)


def trainable_params_info(model: SegMoTE):
    allowed = ("head_gates", "encoder_gate_generator", "dynamic_gate_generator")
    named = {
        n: p for n, p in model.named_parameters()
        if p.requires_grad and any(tok in n for tok in allowed)
    }
    gate_params = [p for n, p in named.items() if "head_gates" in n]
    gen_params = [p for n, p in named.items() if "head_gates" not in n]
    return named, gate_params, gen_params


def snapshot_trainable(named):
    return {k: v.detach().cpu().clone() for k, v in named.items()}


def train_chg_config(
    model: SegMoTE,
    train_samples,
    val_samples,
    device: str,
    *,
    encoder_gates: bool = False,
    encoder_dynamic: bool = False,
    decoder_scope=None,
    decoder_dynamic: bool = False,
    soft_routing_temp=None,
    regularization: float = 0.0,
    lr_decoder: float = 0.01,
    lr_encoder: float = 0.002,
    lr_gen: float = 0.001,
    epochs: int = 5,
    batch_size: int = 8,
    max_steps_per_epoch: int = 200,
    seed: int = 42,
    init_state=None,
    prompt_mix: bool = False,
):
    reset_all_gates(model)
    if encoder_gates:
        model.image_encoder.enable_head_gates(dynamic=encoder_dynamic, hidden_dim=32)
    if decoder_scope is not None:
        model.mask_decoder.transformer.enable_head_gates(scope=decoder_scope, dynamic=decoder_dynamic, hidden_dim=32)
    if init_state is not None:
        model.load_state_dict(init_state, strict=False)

    named, gate_params, gen_params = trainable_params_info(model)
    n_total = sum(p.numel() for p in named.values())
    n_gates = sum(p.numel() for p in gate_params)

    param_groups = []
    enc_gates = [p for n, p in named.items() if "encoder_head_gates" in n]
    dec_gates = [p for n, p in named.items() if "head_gates" in n and "encoder_head_gates" not in n]
    if enc_gates:
        param_groups.append({"params": enc_gates, "lr": lr_encoder})
    if dec_gates:
        param_groups.append({"params": dec_gates, "lr": lr_decoder})
    if gen_params:
        param_groups.append({"params": gen_params, "lr": lr_gen, "weight_decay": 1e-4})

    optimizer = torch.optim.Adam(param_groups)
    rng = random.Random(seed)
    torch.manual_seed(seed)

    use_cached = (not encoder_gates) and ("img_emb" in train_samples[0])
    best_val = -1.0
    best_state = snapshot_trainable(named)
    best_epoch = 0
    history = []

    for ep in range(1, epochs + 1):
        idxs = list(range(len(train_samples)))
        rng.shuffle(idxs)
        if max_steps_per_epoch is not None:
            idxs = idxs[:max_steps_per_epoch * batch_size]

        ep_loss = 0.0
        n_batches = 0
        for start in range(0, len(idxs), batch_size):
            batch = [train_samples[i] for i in idxs[start:start + batch_size]]
            if not batch:
                continue
            optimizer.zero_grad(set_to_none=True)
            ptype = rng.choice(("gt_bbox", "noisy_bbox")) if prompt_mix else "gt_bbox"
            prompt = make_prompt_dict(batch, ptype, device)
            labels = torch.stack([s["mask_512"] for s in batch]).to(device=device, dtype=torch.float32)

            if use_cached:
                img_emb = torch.stack([s["img_emb"] for s in batch]).to(device)
                interm = torch.stack([s["interm"] for s in batch]).to(device)
            elif not encoder_gates:
                imgs = normalize_batch(torch.stack([s["img_u8"] for s in batch]), device)
                with torch.no_grad():
                    img_emb, interm = model.image_forward(imgs)
            else:
                imgs = normalize_batch(torch.stack([s["img_u8"] for s in batch]), device)
                img_emb, interm = model.image_forward(imgs)

            outputs, _, _ = model.forward_decoder(
                img_emb,
                prompt,
                interm_embeddings=interm,
                test_mode=True,
                soft_routing_temp=soft_routing_temp,
            )
            seg_loss = per_image_dice_loss(outputs["masks"], labels)
            loss = seg_loss
            if regularization != 0.0 and gate_params:
                mean_gate = torch.cat([g.reshape(-1) for g in gate_params]).mean()
                loss = loss - regularization * mean_gate
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                for g in gate_params:
                    g.clamp_(0.0, 1.0)
            ep_loss += float(seg_loss.item())
            n_batches += 1

        val_eval, _ = evaluate_model(
            model,
            val_samples,
            device,
            prompt_type="gt_bbox",
            use_cached_emb=use_cached,
            soft_routing_temp=soft_routing_temp,
            batch_size=batch_size,
        )
        g_mean = float(torch.cat([g.detach().cpu().reshape(-1) for g in gate_params]).mean().item()) if gate_params else 1.0
        history.append({
            "epoch": ep,
            "train_dice_loss": ep_loss / max(n_batches, 1),
            "val_dice": val_eval["dice"],
            "val_iou": val_eval["iou"],
            "gate_mean": g_mean,
        })
        if val_eval["dice"] > best_val:
            best_val = val_eval["dice"]
            best_state = snapshot_trainable(named)
            best_epoch = ep

    model.load_state_dict(best_state, strict=False)
    gate_snapshot = {
        k: v.tolist() for k, v in best_state.items() if "head_gates" in k
    }
    return {
        "num_total_params": n_total,
        "num_gate_params": n_gates,
        "best_epoch": best_epoch,
        "best_val_dice": best_val,
        "history": history,
        "gate_values": gate_snapshot,
        "state_dict": best_state,
    }


def run_self_checks(model: SegMoTE, sample_batch, device: str):
    print("\n=== STARTUP SELF-CHECKS ===", flush=True)
    imgs = normalize_batch(torch.stack([s["img_u8"] for s in sample_batch]), device)
    prompt = make_prompt_dict(sample_batch, "gt_bbox", device)
    labels = torch.stack([s["mask_512"] for s in sample_batch]).to(device=device, dtype=torch.float32)

    reset_all_gates(model)
    with torch.no_grad():
        emb0, interm0 = model.image_forward(imgs)
        out0, _, _ = model.forward_decoder(emb0, prompt, interm0, test_mode=True)
        m0 = out0["masks"].clone()

    # Check 1: Encoder 144 + Decoder 56 dynamic all-ones identity
    model.image_encoder.enable_head_gates(dynamic=True)
    model.mask_decoder.transformer.enable_head_gates(scope="decoder_all_56", dynamic=True)
    with torch.no_grad():
        emb1, interm1 = model.image_forward(imgs)
        out1, _, _ = model.forward_decoder(emb1, prompt, interm1, test_mode=True)
        diff1 = float((out1["masks"] - m0).abs().max().item())
    assert diff1 == 0.0, f"Encoder+Decoder dynamic identity failed: {diff1}"

    # Check 2: Gradient flow to all 144 encoder + 56 decoder gates
    emb_g, interm_g = model.image_forward(imgs)
    out_g, _, _ = model.forward_decoder(emb_g, prompt, interm_g, test_mode=True, soft_routing_temp=0.05)
    loss = per_image_dice_loss(out_g["masks"], labels)
    loss.backward()
    enc_grad = model.image_encoder.encoder_head_gates.grad
    assert enc_grad is not None and float(enc_grad.abs().sum().item()) > 0, "No grad to encoder_head_gates!"
    nz_enc = int((enc_grad.abs() > 0).sum().item())
    dec_grads = [p.grad for n, p in model.named_parameters() if "head_gates" in n and "encoder" not in n]
    nz_dec = sum(int((g.abs() > 0).sum().item()) for g in dec_grads if g is not None)
    print(f"  [PASS] Identity max_abs_diff={diff1:.1e} | Non-zero grads: encoder={nz_enc}/144, decoder={nz_dec}/56", flush=True)

    # Check 3: Per-expert 96 identity
    reset_all_gates(model)
    model.mask_decoder.transformer.enable_head_gates(scope="per_expert_96", dynamic=False)
    with torch.no_grad():
        out2, _, _ = model.forward_decoder(emb0, prompt, interm0, test_mode=True)
        diff2 = float((out2["masks"] - m0).abs().max().item())
    assert diff2 == 0.0, f"Per-expert 96 identity failed: {diff2}"
    print(f"  [PASS] Per-expert 96 identity max_abs_diff={diff2:.1e}", flush=True)
    reset_all_gates(model)


def save_json(path: Path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main():
    t_start = time.time()
    device = "cuda:0"
    torch.set_num_threads(4)
    out_dir = REPO / "outputs" / "overnight_chg_suite"
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.json"

    pretrain_path = REPO.parent / "SegMoTE-assets" / "checkpoints" / "segmote.pth"
    isic_train_manifest = REPO / "outputs" / "chg_isic_expanded" / "data" / "ISIC_combined" / "dataset.json"
    isic_test_manifest = REPO.parent / "SegMoTE-assets" / "dataset" / "ISIC2016" / "dataset.json"
    chaos_manifest = REPO / "outputs" / "datasets" / "CHAOS_MRI_liver" / "dataset.json"

    print("Loading SegMoTE model...", flush=True)
    model = build_model(pretrain_path, device)

    # Load datasets
    print("\nLoading ISIC and CHAOS MRI datasets...", flush=True)
    isic_comb = json.loads(isic_train_manifest.read_text(encoding="utf-8"))
    isic_test_j = json.loads(isic_test_manifest.read_text(encoding="utf-8"))
    chaos_j = json.loads(chaos_manifest.read_text(encoding="utf-8"))

    # Split CHAOS 16 training patients into 13 train + 3 val; keep 4 official val patients as strictly held-out test
    chaos_train_cases = sorted({e["case"] for e in chaos_j["training"]})
    rng_c = random.Random(42)
    rng_c.shuffle(chaos_train_cases)
    chaos_val_cases = set(chaos_train_cases[:3])
    chaos_tr_entries = [e for e in chaos_j["training"] if e["case"] not in chaos_val_cases]
    chaos_va_entries = [e for e in chaos_j["training"] if e["case"] in chaos_val_cases]
    chaos_te_entries = chaos_j["validation"]

    isic_train = load_samples_fast(isic_comb["training"], isic_train_manifest.parent, keep_ori_label=False)
    isic_val = load_samples_fast(isic_comb["validation"], isic_train_manifest.parent, keep_ori_label=True)
    isic_test = load_samples_fast(isic_test_j["test"], isic_test_manifest.parent, keep_ori_label=True)

    chaos_train = load_samples_fast(chaos_tr_entries, chaos_manifest.parent, keep_ori_label=False)
    chaos_val = load_samples_fast(chaos_va_entries, chaos_manifest.parent, keep_ori_label=True)
    chaos_test = load_samples_fast(chaos_te_entries, chaos_manifest.parent, keep_ori_label=True)

    print(
        f"Dataset sizes: ISIC ({len(isic_train)} tr / {len(isic_val)} val / {len(isic_test)} test) | "
        f"CHAOS MRI ({len(chaos_train)} tr / {len(chaos_val)} val [cases {sorted(chaos_val_cases)}] / "
        f"{len(chaos_test)} held-out test [cases {chaos_j['split']['validation_cases']}])",
        flush=True,
    )

    run_self_checks(model, isic_test[:2], device)

    print("\nPrecomputing frozen image embeddings for fast decoder sweeps...", flush=True)
    attach_frozen_embeddings(model, isic_test, device, batch_size=8)
    attach_frozen_embeddings(model, isic_val, device, batch_size=8)
    attach_frozen_embeddings(model, isic_train, device, batch_size=8)
    attach_frozen_embeddings(model, chaos_test, device, batch_size=8)
    attach_frozen_embeddings(model, chaos_val, device, batch_size=8)
    attach_frozen_embeddings(model, chaos_train, device, batch_size=8)

    report = {
        "meta": {
            "isic_sizes": [len(isic_train), len(isic_val), len(isic_test)],
            "chaos_sizes": [len(chaos_train), len(chaos_val), len(chaos_test)],
            "chaos_val_cases": sorted(chaos_val_cases),
            "chaos_test_cases": chaos_j["split"]["validation_cases"],
        },
        "baselines": {},
        "suite_a_decoder_advanced": {},
        "suite_b_full_model_200": {},
        "suite_c_guider_synergy": {},
    }
    saved_ckpts = {}

    # =========================================================================
    # BASELINES across both modalities & 3 prompt types
    # =========================================================================
    print("\n=== BASELINES (ISIC2016 & CHAOS MRI x 3 prompts) ===", flush=True)
    reset_all_gates(model)
    base_per_img = {}
    base_gcache = {}
    for mod_name, val_s, test_s in (("ISIC", isic_val, isic_test), ("CHAOS_MRI", chaos_val, chaos_test)):
        report["baselines"][mod_name] = {}
        base_per_img[mod_name] = {}
        for ptype in ("gt_bbox", "noisy_bbox", "point_1"):
            ev, gcache = evaluate_model(
                model, test_s, device, prompt_type=ptype, use_cached_emb=True,
                collect_guider=(ptype == "gt_bbox"),
            )
            report["baselines"][mod_name][ptype] = {"dice": ev["dice"], "iou": ev["iou"]}
            base_per_img[mod_name][ptype] = ev["per_image_dice"]
            if ptype == "gt_bbox":
                _, val_gc = evaluate_model(model, val_s, device, prompt_type="gt_bbox", use_cached_emb=True, collect_guider=True)
                base_gcache[mod_name] = (val_gc, gcache)
            print(f"  [BASE] {mod_name:9s} {ptype:10s}: Dice={ev['dice']:.6f} IoU={ev['iou']:.6f}", flush=True)
    save_json(results_path, report)

    # =========================================================================
    # SUITE A: Decoder-Only Advanced CHG (2B, 2C, 3A, 3B) on ISIC & CHAOS
    # =========================================================================
    print("\n=== SUITE A: Decoder-Only Advanced CHG (2B, 2C, 3A, 3B) ===", flush=True)
    dec_configs = [
        ("dec_t2i_16", dict(decoder_scope="t2i", decoder_dynamic=False, soft_routing_temp=None)),
        ("dec_post16_2B", dict(decoder_scope="post_router_16", decoder_dynamic=False, soft_routing_temp=None)),
        ("dec_all56_soft_2C", dict(decoder_scope="decoder_all_56", decoder_dynamic=False, soft_routing_temp=0.05)),
        ("dec_per_expert_96_3A", dict(decoder_scope="per_expert_96", decoder_dynamic=False, soft_routing_temp=0.05)),
        ("dec_post_per_expert_40_2B3A", dict(decoder_scope="post_per_expert_40", decoder_dynamic=False, soft_routing_temp=None)),
        ("dec_dynamic_56_3B", dict(decoder_scope="decoder_all_56", decoder_dynamic=True, soft_routing_temp=0.05)),
    ]

    for mod_name, tr_s, va_s, te_s in (
        ("ISIC", isic_train, isic_val, isic_test),
        ("CHAOS_MRI", chaos_train, chaos_val, chaos_test),
    ):
        report["suite_a_decoder_advanced"][mod_name] = {}
        print(f"\n--- Suite A on {mod_name} ---", flush=True)
        for cfg_name, kwargs in dec_configs:
            t0 = time.time()
            fit = train_chg_config(
                model, tr_s, va_s, device,
                encoder_gates=False,
                epochs=5,
                batch_size=8,
                max_steps_per_epoch=120,
                seed=42,
                **kwargs,
            )
            saved_ckpts[f"suiteA_{mod_name}_{cfg_name}"] = fit.pop("state_dict")
            evals = {}
            for ptype in ("gt_bbox", "noisy_bbox", "point_1"):
                # Evaluate both hard routing and (if trained with soft routing) soft routing
                ev_h, _ = evaluate_model(model, te_s, device, prompt_type=ptype, use_cached_emb=True, soft_routing_temp=None)
                ci_h = paired_bootstrap_ci(ev_h["per_image_dice"], base_per_img[mod_name][ptype])
                evals[ptype] = {
                    "hard_dice": ev_h["dice"],
                    "hard_iou": ev_h["iou"],
                    "hard_vs_base": ci_h,
                }
                if kwargs["soft_routing_temp"] is not None:
                    ev_s, _ = evaluate_model(
                        model, te_s, device, prompt_type=ptype, use_cached_emb=True,
                        soft_routing_temp=kwargs["soft_routing_temp"],
                    )
                    ci_s = paired_bootstrap_ci(ev_s["per_image_dice"], base_per_img[mod_name][ptype])
                    evals[ptype]["soft_dice"] = ev_s["dice"]
                    evals[ptype]["soft_iou"] = ev_s["iou"]
                    evals[ptype]["soft_vs_base"] = ci_s
            report["suite_a_decoder_advanced"][mod_name][cfg_name] = {"train": fit, "test": evals}
            gt_r = evals["gt_bbox"]
            nb_r = evals["noisy_bbox"]
            pt_r = evals["point_1"]
            soft_str = f" (soft {gt_r['soft_dice']:.4f} {gt_r['soft_vs_base']['delta_pp']:+.2f}pp)" if "soft_dice" in gt_r else ""
            print(
                f"  {cfg_name:28s} ({time.time()-t0:4.1f}s, params={fit['num_total_params']:5d}) | "
                f"gt={gt_r['hard_dice']:.4f} ({gt_r['hard_vs_base']['delta_pp']:+.2f}pp){soft_str} | "
                f"noisy={nb_r['hard_dice']:.4f} ({nb_r['hard_vs_base']['delta_pp']:+.2f}pp) | "
                f"pt1={pt_r['hard_dice']:.4f} ({pt_r['hard_vs_base']['delta_pp']:+.2f}pp)",
                flush=True,
            )
        save_json(results_path, report)

    # =========================================================================
    # SUITE B: Full-Model CHG (ViT Encoder 144 heads + Decoder 56 heads = 200)
    # =========================================================================
    print("\n=== SUITE B: Full-Model CHG (ViT Encoder 144 + Decoder 56 = 200 Heads) ===", flush=True)

    def _eval_full_all_prompts(model_ref, mod_name, te_s, soft_temp=None):
        res = {}
        for ptype in ("gt_bbox", "noisy_bbox", "point_1"):
            ev, _ = evaluate_model(
                model_ref, te_s, device, prompt_type=ptype, use_cached_emb=False,
                soft_routing_temp=soft_temp, batch_size=8,
            )
            ci = paired_bootstrap_ci(ev["per_image_dice"], base_per_img[mod_name][ptype])
            res[ptype] = {"dice": ev["dice"], "iou": ev["iou"], "vs_base": ci}
        return res

    # B1 & B2: Modality-specific Encoder-144 and Full-200 (+ G+ / G- causal branches for head analysis!)
    mod_static_200_states = {}
    mod_causal_gates = {}
    for mod_name, tr_s, va_s, te_s in (
        ("ISIC", isic_train, isic_val, isic_test),
        ("CHAOS_MRI", chaos_train, chaos_val, chaos_test),
    ):
        report["suite_b_full_model_200"][mod_name] = {}
        print(f"\n--- Suite B on {mod_name} ---", flush=True)

        # 1) Encoder-only 144 heads
        t0 = time.time()
        fit_enc = train_chg_config(
            model, tr_s, va_s, device,
            encoder_gates=True, encoder_dynamic=False,
            decoder_scope=None, soft_routing_temp=0.05,
            lr_encoder=0.005, epochs=5, batch_size=4, max_steps_per_epoch=120, seed=42,
        )
        saved_ckpts[f"suiteB_{mod_name}_enc144"] = fit_enc.pop("state_dict")
        ev_enc_h = _eval_full_all_prompts(model, mod_name, te_s, soft_temp=None)
        ev_enc_s = _eval_full_all_prompts(model, mod_name, te_s, soft_temp=0.05)
        report["suite_b_full_model_200"][mod_name]["enc144_static"] = {
            "train": fit_enc, "test_hard": ev_enc_h, "test_soft": ev_enc_s,
        }
        print(
            f"  enc144_static   ({time.time()-t0:5.1f}s) | "
            f"gt={ev_enc_h['gt_bbox']['dice']:.4f} ({ev_enc_h['gt_bbox']['vs_base']['delta_pp']:+.2f}pp) "
            f"noisy={ev_enc_h['noisy_bbox']['dice']:.4f} ({ev_enc_h['noisy_bbox']['vs_base']['delta_pp']:+.2f}pp) "
            f"pt1={ev_enc_h['point_1']['dice']:.4f} ({ev_enc_h['point_1']['vs_base']['delta_pp']:+.2f}pp)",
            flush=True,
        )

        # 2) Full 200 heads (Encoder 144 + Decoder 56) static
        t0 = time.time()
        fit_200 = train_chg_config(
            model, tr_s, va_s, device,
            encoder_gates=True, encoder_dynamic=False,
            decoder_scope="decoder_all_56", decoder_dynamic=False,
            soft_routing_temp=0.05,
            lr_encoder=0.005, lr_decoder=0.008, epochs=6, batch_size=4, max_steps_per_epoch=120, seed=42,
        )
        st_200 = fit_200.pop("state_dict")
        mod_static_200_states[mod_name] = st_200
        saved_ckpts[f"suiteB_{mod_name}_full200_static"] = st_200
        ev_200_h = _eval_full_all_prompts(model, mod_name, te_s, soft_temp=None)
        ev_200_s = _eval_full_all_prompts(model, mod_name, te_s, soft_temp=0.05)
        report["suite_b_full_model_200"][mod_name]["full200_static"] = {
            "train": fit_200, "test_hard": ev_200_h, "test_soft": ev_200_s,
        }
        print(
            f"  full200_static  ({time.time()-t0:5.1f}s) | "
            f"gt={ev_200_h['gt_bbox']['dice']:.4f} ({ev_200_h['gt_bbox']['vs_base']['delta_pp']:+.2f}pp, "
            f"CI [{ev_200_h['gt_bbox']['vs_base']['ci95_pp'][0]:+.2f}, {ev_200_h['gt_bbox']['vs_base']['ci95_pp'][1]:+.2f}]) "
            f"soft={ev_200_s['gt_bbox']['dice']:.4f} ({ev_200_s['gt_bbox']['vs_base']['delta_pp']:+.2f}pp) | "
            f"noisy={ev_200_h['noisy_bbox']['dice']:.4f} ({ev_200_h['noisy_bbox']['vs_base']['delta_pp']:+.2f}pp) | "
            f"pt1={ev_200_h['point_1']['dice']:.4f} ({ev_200_h['point_1']['vs_base']['delta_pp']:+.2f}pp)",
            flush=True,
        )

        # 3) Standard CHG causal branches G+ (reg=+0.02) and G- (reg=-0.02) on full 200 heads for causal classification
        mod_causal_gates[mod_name] = {}
        for branch_name, reg_val in (("G+", 0.02), ("G-", -0.02)):
            fit_c = train_chg_config(
                model, tr_s, va_s, device,
                encoder_gates=True, encoder_dynamic=False,
                decoder_scope="decoder_all_56", decoder_dynamic=False,
                soft_routing_temp=0.05, regularization=reg_val,
                lr_encoder=0.005, lr_decoder=0.008, epochs=4, batch_size=4, max_steps_per_epoch=100, seed=42,
            )
            saved_ckpts[f"suiteB_{mod_name}_causal_{branch_name}"] = fit_c.pop("state_dict")
            mod_causal_gates[mod_name][branch_name] = fit_c["gate_values"]
            ev_c = _eval_full_all_prompts(model, mod_name, te_s, soft_temp=None)
            report["suite_b_full_model_200"][mod_name][f"causal_{branch_name}"] = {
                "train": fit_c, "test_hard": ev_c,
            }
            print(
                f"  causal_{branch_name:2s}       | val={fit_c['best_val_dice']:.4f} "
                f"gt={ev_c['gt_bbox']['dice']:.4f} ({ev_c['gt_bbox']['vs_base']['delta_pp']:+.2f}pp) "
                f"gate_mean={fit_c['history'][fit_c['best_epoch']-1]['gate_mean']:.3f}",
                flush=True,
            )

        # 4) Modality-specific Full-200 Dynamic CHG (with prompt_mix=True for robustness)
        t0 = time.time()
        fit_dyn = train_chg_config(
            model, tr_s, va_s, device,
            encoder_gates=True, encoder_dynamic=True,
            decoder_scope="decoder_all_56", decoder_dynamic=True,
            soft_routing_temp=0.05,
            lr_encoder=0.004, lr_decoder=0.006, lr_gen=0.001,
            epochs=6, batch_size=4, max_steps_per_epoch=120, seed=42,
            init_state=st_200, prompt_mix=True,
        )
        saved_ckpts[f"suiteB_{mod_name}_full200_dynamic"] = fit_dyn.pop("state_dict")
        ev_dyn_h = _eval_full_all_prompts(model, mod_name, te_s, soft_temp=None)
        ev_dyn_s = _eval_full_all_prompts(model, mod_name, te_s, soft_temp=0.05)
        report["suite_b_full_model_200"][mod_name]["full200_dynamic"] = {
            "train": fit_dyn, "test_hard": ev_dyn_h, "test_soft": ev_dyn_s,
        }
        print(
            f"  full200_dynamic ({time.time()-t0:5.1f}s) | "
            f"gt={ev_dyn_h['gt_bbox']['dice']:.4f} ({ev_dyn_h['gt_bbox']['vs_base']['delta_pp']:+.2f}pp) "
            f"soft={ev_dyn_s['gt_bbox']['dice']:.4f} ({ev_dyn_s['gt_bbox']['vs_base']['delta_pp']:+.2f}pp) | "
            f"noisy={ev_dyn_h['noisy_bbox']['dice']:.4f} ({ev_dyn_h['noisy_bbox']['vs_base']['delta_pp']:+.2f}pp) | "
            f"pt1={ev_dyn_h['point_1']['dice']:.4f} ({ev_dyn_h['point_1']['vs_base']['delta_pp']:+.2f}pp)",
            flush=True,
        )
        save_json(results_path, report)

    # =========================================================================
    # B3: Cross-Modality Conflict Test & Head Correlation Analysis
    # =========================================================================
    print("\n=== B3: Cross-Modality Conflict Test (ISIC <-> CHAOS MRI) ===", flush=True)
    cross_res = {}
    reset_all_gates(model)
    model.image_encoder.enable_head_gates(dynamic=False)
    model.mask_decoder.transformer.enable_head_gates(scope="decoder_all_56", dynamic=False)

    for src_mod, tgt_mod, tgt_s in (
        ("ISIC", "CHAOS_MRI", chaos_test),
        ("CHAOS_MRI", "ISIC", isic_test),
    ):
        model.load_state_dict(mod_static_200_states[src_mod], strict=False)
        ev_cross = _eval_full_all_prompts(model, tgt_mod, tgt_s, soft_temp=None)
        cross_res[f"{src_mod}_to_{tgt_mod}"] = ev_cross
        print(
            f"  Transfer {src_mod:9s} -> {tgt_mod:9s} | "
            f"gt={ev_cross['gt_bbox']['dice']:.4f} ({ev_cross['gt_bbox']['vs_base']['delta_pp']:+.2f}pp) | "
            f"noisy={ev_cross['noisy_bbox']['dice']:.4f} ({ev_cross['noisy_bbox']['vs_base']['delta_pp']:+.2f}pp) | "
            f"pt1={ev_cross['point_1']['dice']:.4f} ({ev_cross['point_1']['vs_base']['delta_pp']:+.2f}pp)",
            flush=True,
        )

    # Compute 200-head correlation & top conflicting heads between ISIC and CHAOS MRI
    def _flatten_200(state_dict):
        vecs, names = [], []
        enc = state_dict["image_encoder.encoder_head_gates"].numpy()  # [12, 12]
        for l in range(enc.shape[0]):
            for h in range(enc.shape[1]):
                vecs.append(float(enc[l, h]))
                names.append(f"enc.L{l}.H{h}")
        for k in sorted(state_dict.keys()):
            if "head_gates" in k and "encoder" not in k:
                arr = state_dict[k].numpy().reshape(-1)
                short = k.replace("mask_decoder.transformer.", "dec.").replace(".head_gates", "")
                for h, val in enumerate(arr):
                    vecs.append(float(val))
                    names.append(f"{short}.H{h}")
        return np.array(vecs, dtype=np.float64), names

    v_isic, h_names = _flatten_200(mod_static_200_states["ISIC"])
    v_chaos, _ = _flatten_200(mod_static_200_states["CHAOS_MRI"])
    corr_all = float(np.corrcoef(v_isic, v_chaos)[0, 1])
    corr_enc = float(np.corrcoef(v_isic[:144], v_chaos[:144])[0, 1])
    corr_dec = float(np.corrcoef(v_isic[144:], v_chaos[144:])[0, 1])
    diffs = np.abs(v_isic - v_chaos)
    top_idx = np.argsort(diffs)[::-1][:15]
    top_conflicts = [
        {"head": h_names[i], "isic_gate": round(float(v_isic[i]), 3), "chaos_gate": round(float(v_chaos[i]), 3),
         "abs_diff": round(float(diffs[i]), 3)}
        for i in top_idx
    ]
    cross_res["head_profile_comparison"] = {
        "pearson_r_all_200": corr_all,
        "pearson_r_enc_144": corr_enc,
        "pearson_r_dec_56": corr_dec,
        "isic_mean_gate": float(v_isic.mean()),
        "chaos_mean_gate": float(v_chaos.mean()),
        "top_conflicting_heads": top_conflicts,
    }
    report["suite_b_full_model_200"]["cross_modality_conflict"] = cross_res
    print(f"  200-head correlation ISIC vs CHAOS: all={corr_all:.3f}, enc144={corr_enc:.3f}, dec56={corr_dec:.3f}", flush=True)
    save_json(results_path, report)

    # =========================================================================
    # B4: Unified Multimodal Joint CHG (Static 200 vs Dynamic 200)
    # =========================================================================
    print("\n=== B4: Unified Multimodal Joint CHG (ISIC + CHAOS MRI) ===", flush=True)
    # Balanced joint pool: oversample CHAOS (515->1545) to balance ISIC (2311)
    joint_train = list(isic_train) + list(chaos_train) * 3
    joint_val = list(isic_val) + list(chaos_val)
    joint_res = {}

    for mode_name, is_dyn in (("joint_static_200", False), ("joint_dynamic_200", True)):
        t0 = time.time()
        fit_j = train_chg_config(
            model, joint_train, joint_val, device,
            encoder_gates=True, encoder_dynamic=is_dyn,
            decoder_scope="decoder_all_56", decoder_dynamic=is_dyn,
            soft_routing_temp=0.05,
            lr_encoder=0.004, lr_decoder=0.006, lr_gen=0.001,
            epochs=6, batch_size=4, max_steps_per_epoch=160, seed=42,
            prompt_mix=True,
        )
        saved_ckpts[f"suiteB_{mode_name}"] = fit_j.pop("state_dict")
        ev_isic_h = _eval_full_all_prompts(model, "ISIC", isic_test, soft_temp=None)
        ev_isic_s = _eval_full_all_prompts(model, "ISIC", isic_test, soft_temp=0.05)
        ev_chaos_h = _eval_full_all_prompts(model, "CHAOS_MRI", chaos_test, soft_temp=None)
        ev_chaos_s = _eval_full_all_prompts(model, "CHAOS_MRI", chaos_test, soft_temp=0.05)
        joint_res[mode_name] = {
            "train": fit_j,
            "ISIC_hard": ev_isic_h, "ISIC_soft": ev_isic_s,
            "CHAOS_MRI_hard": ev_chaos_h, "CHAOS_MRI_soft": ev_chaos_s,
        }
        print(
            f"  {mode_name:18s} ({time.time()-t0:5.1f}s, params={fit_j['num_total_params']}) | "
            f"ISIC gt={ev_isic_h['gt_bbox']['dice']:.4f} ({ev_isic_h['gt_bbox']['vs_base']['delta_pp']:+.2f}pp) "
            f"noisy={ev_isic_h['noisy_bbox']['dice']:.4f} ({ev_isic_h['noisy_bbox']['vs_base']['delta_pp']:+.2f}pp) | "
            f"CHAOS gt={ev_chaos_h['gt_bbox']['dice']:.4f} ({ev_chaos_h['gt_bbox']['vs_base']['delta_pp']:+.2f}pp) "
            f"noisy={ev_chaos_h['noisy_bbox']['dice']:.4f} ({ev_chaos_h['noisy_bbox']['vs_base']['delta_pp']:+.2f}pp)",
            flush=True,
        )
    report["suite_b_full_model_200"]["unified_multimodal_joint"] = joint_res
    save_json(results_path, report)

    # =========================================================================
    # SUITE C: CHG x GUIDER Synergy & Calibration / Failure Detection AUROC
    # =========================================================================
    print("\n=== SUITE C: CHG x GUIDER Synergy & Reliability Metrics ===", flush=True)
    for mod_name, va_s, te_s in (("ISIC", isic_val, isic_test), ("CHAOS_MRI", chaos_val, chaos_test)):
        report["suite_c_guider_synergy"][mod_name] = {}
        # 1) Baseline + GUIDER rules
        val_gc, test_gc = base_gcache[mod_name]
        base_g = evaluate_guider_rules(val_gc, test_gc)
        report["suite_c_guider_synergy"][mod_name]["baseline"] = base_g
        print(
            f"  [SYNERGY] {mod_name:9s} BASELINE        | hard={base_g['hard_router']['dice']:.4f} "
            f"dir_raw={base_g['dirichlet_raw']['dice']:.4f} "
            f"dir_cal={base_g['dirichlet_calibrated']['dice']:.4f} "
            f"unc_fb={base_g['uncertainty_gated_fallback']['dice']:.4f} "
            f"(AUROC={base_g['hard_router']['failure_auroc']:.3f}, ECE={base_g['dirichlet_raw']['ece']:.4f})",
            flush=True,
        )

        # 2) Full-200 static CHG + GUIDER rules
        reset_all_gates(model)
        model.image_encoder.enable_head_gates(dynamic=False)
        model.mask_decoder.transformer.enable_head_gates(scope="decoder_all_56", dynamic=False)
        model.load_state_dict(mod_static_200_states[mod_name], strict=False)
        _, vgc200 = evaluate_model(model, va_s, device, prompt_type="gt_bbox", use_cached_emb=False, collect_guider=True)
        _, tgc200 = evaluate_model(model, te_s, device, prompt_type="gt_bbox", use_cached_emb=False, collect_guider=True)
        g200 = evaluate_guider_rules(vgc200, tgc200)
        report["suite_c_guider_synergy"][mod_name]["full200_static"] = g200
        print(
            f"  [SYNERGY] {mod_name:9s} FULL200_STATIC  | hard={g200['hard_router']['dice']:.4f} "
            f"dir_raw={g200['dirichlet_raw']['dice']:.4f} "
            f"dir_cal={g200['dirichlet_calibrated']['dice']:.4f} "
            f"unc_fb={g200['uncertainty_gated_fallback']['dice']:.4f} "
            f"(AUROC={g200['hard_router']['failure_auroc']:.3f}, ECE={g200['dirichlet_raw']['ece']:.4f})",
            flush=True,
        )

        # 3) Joint-dynamic-200 CHG + GUIDER rules
        reset_all_gates(model)
        model.image_encoder.enable_head_gates(dynamic=True)
        model.mask_decoder.transformer.enable_head_gates(scope="decoder_all_56", dynamic=True)
        model.load_state_dict(saved_ckpts["suiteB_joint_dynamic_200"], strict=False)
        _, vgcjd = evaluate_model(model, va_s, device, prompt_type="gt_bbox", use_cached_emb=False, collect_guider=True)
        _, tgcjd = evaluate_model(model, te_s, device, prompt_type="gt_bbox", use_cached_emb=False, collect_guider=True)
        gjd = evaluate_guider_rules(vgcjd, tgcjd)
        report["suite_c_guider_synergy"][mod_name]["joint_dynamic_200"] = gjd
        print(
            f"  [SYNERGY] {mod_name:9s} JOINT_DYN_200   | hard={gjd['hard_router']['dice']:.4f} "
            f"dir_raw={gjd['dirichlet_raw']['dice']:.4f} "
            f"dir_cal={gjd['dirichlet_calibrated']['dice']:.4f} "
            f"unc_fb={gjd['uncertainty_gated_fallback']['dice']:.4f} "
            f"(AUROC={gjd['hard_router']['failure_auroc']:.3f}, ECE={gjd['dirichlet_raw']['ece']:.4f})",
            flush=True,
        )

    save_json(results_path, report)
    torch.save(saved_ckpts, out_dir / "checkpoints.pth")
    print(f"\nALL OVERNIGHT SUITES COMPLETED in {(time.time() - t_start)/60:.1f} min! Saved to {results_path}", flush=True)


if __name__ == "__main__":
    main()
