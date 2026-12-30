"""Hyperparameter Stability & Robustness Sweep for Core SegMoTE + ModalityCHGBank-PE272.

Sweeps 4 key hyperparameter axes around the default config (tau=0.05, lr_gate=0.002,
router_hidden=64, router_temp=1.0, seed=42) on all 5 modalities x 3 prompts (gt_bbox, noisy_bbox, point_1):
  1. 2C Soft-Routing Temperature tau      in {0.01, 0.02, 0.05, 0.10, 0.25, 0.50}
  2. CHG Gate Learning Rate lr_gate       in {0.0005, 0.001, 0.002, 0.005, 0.010}
  3. Modality Router hidden_dim & temp    in hidden={16, 32, 64, 128} and temp={0.5, 1.0, 2.0, 4.0}
  4. Multi-Seed Reproducibility (5 seeds) in {7, 42, 123, 2024, 2025}

Outputs (under outputs/hparam_robustness/):
  - results.json
  - fig_hparam_robustness.png
"""

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(1)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from chg_bank import ModalityCHGBank
from tools.run_5modality_chg_study import MODALITIES, load_modality_splits
from tools.run_multimodal_chg_vs_lora import (
    PROMPTS,
    build_balanced_train_and_schedule,
    eval_val_macro_3prompt,
)
from tools.run_overnight_chg_suite import (
    build_model,
    make_prompt_dict,
    normalize_batch,
    per_image_dice_loss,
    reset_all_gates,
    save_json,
)

OUT_DIR = REPO / "outputs" / "hparam_robustness"
PE272_JSON = REPO / "outputs" / "enc_per_expert_study" / "results.json"
BASE_5MOD_JSON = REPO / "outputs" / "multimodal_5mod_study" / "results.json"


@torch.no_grad()
def extract_all_fingerprints(model, bank_helper, joint_tr_tagged, all_va, device):
    """Pre-compute frozen Pre-Block-0 fingerprints once (~3s) so all router configs train in <1s."""
    fps_tr, y_tr = [], []
    for st in range(0, len(joint_tr_tagged), 16):
        chunk = joint_tr_tagged[st:st + 16]
        imgs = normalize_batch(torch.stack([s["img_u8"] for _, s in chunk]), device)
        fps_tr.append(bank_helper.extract_fingerprint(imgs, model.image_encoder).cpu())
        y_tr.extend([m_i for m_i, _ in chunk])
    fp_tr_all = torch.cat(fps_tr, dim=0).to(device)
    y_tr_all = torch.tensor(y_tr, dtype=torch.long, device=device)

    fps_va = {}
    for m_i, mod in enumerate(MODALITIES):
        chunks = []
        for st in range(0, len(all_va[mod]), 16):
            batch = all_va[mod][st:st + 16]
            imgs = normalize_batch(torch.stack([s["img_u8"] for s in batch]), device)
            chunks.append(bank_helper.extract_fingerprint(imgs, model.image_encoder).cpu())
        fps_va[mod] = (torch.cat(chunks, dim=0).to(device), m_i)
    return fp_tr_all, y_tr_all, fps_va


def train_frozen_router(bank, fp_tr_all, y_tr_all, fps_va, device, seed=42, epochs=35):
    """Stage 1: Train Pre-Block-0 router MLP on frozen fingerprints, then freeze it."""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(bank.router.parameters(), lr=3e-3, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    best_acc, best_ce, best_sd = -1.0, 1e9, None

    for _ in range(epochs):
        bank.router.train()
        perm = torch.randperm(len(fp_tr_all), device=device)
        for st in range(0, len(fp_tr_all), 64):
            idx = perm[st:st + 64]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(bank.router(fp_tr_all[idx]), y_tr_all[idx])
            loss.backward()
            opt.step()
        sched.step()

        bank.router.eval()
        with torch.no_grad():
            accs, ces = [], []
            for _, (fp_v, m_i) in fps_va.items():
                logits = bank.router(fp_v)
                tgt = torch.full((len(fp_v),), m_i, dtype=torch.long, device=device)
                accs.append(float((logits.argmax(dim=-1) == tgt).float().mean().item()))
                ces.append(float(F.cross_entropy(logits, tgt).item()))
            m_acc, m_ce = float(np.mean(accs)), float(np.mean(ces))
            if (m_acc > best_acc + 1e-6) or (abs(m_acc - best_acc) <= 1e-6 and m_ce < best_ce):
                best_acc, best_ce = m_acc, m_ce
                best_sd = {k: v.detach().cpu().clone() for k, v in bank.router.state_dict().items()}

    bank.router.load_state_dict(best_sd)
    bank.router.eval()
    for p in bank.router.parameters():
        p.requires_grad_(False)
    return best_acc


@torch.no_grad()
def eval_bank_5mod_fast(model, bank, all_te, device, soft_eval_temp=0.05, batch_size=8):
    """Evaluate Hard & Soft Dice across all 5 test sets x 3 prompts, sharing 1 ViT forward per batch."""
    bank.eval()
    per_mod = {}
    router_accs = {}

    for m_i, mod in enumerate(MODALITIES):
        samples = all_te[mod]
        hard_d = {p: [] for p in PROMPTS}
        soft_d = {p: [] for p in PROMPTS}
        r_ok, r_tot = 0, 0

        for st in range(0, len(samples), batch_size):
            batch = samples[st:st + batch_size]
            imgs = normalize_batch(torch.stack([s["img_u8"] for s in batch]), device)
            enc_g, dec_g, r_logits, _ = bank.route(imgs, model.image_encoder)
            preds_m = r_logits.argmax(dim=-1).detach().cpu().tolist()
            for pm in preds_m:
                r_tot += 1
                r_ok += int(pm == m_i)

            model.image_encoder._external_dynamic_gates = enc_g
            model.mask_decoder.transformer._external_dynamic_gates = dec_g
            try:
                emb, interm = model.image_forward(imgs)
                for ptype in PROMPTS:
                    pr = make_prompt_dict(batch, ptype, device)
                    # Single forward returning all 4 expert logits + token_scores!
                    out, _, moe_idx = model.forward_decoder(
                        emb, pr, interm_embeddings=interm, test_mode=True, return_expert_logits=True
                    )
                    exp_logits = out["expert_logits"].detach().cpu().float()  # [B, 4, 128, 128]
                    t_scores = out["token_scores"].detach().cpu().float()     # [B, 4]
                    moe_list = moe_idx.detach().cpu().tolist()
                    w_soft = F.softmax(t_scores / float(soft_eval_temp), dim=1)  # [B, 4]

                    for j, s in enumerate(batch):
                        gt = (s["ori_mask"].numpy() > 0)
                        # Hard mask
                        mh = exp_logits[j:j + 1, int(moe_list[j]):int(moe_list[j]) + 1]
                        ph = F.interpolate(mh, size=gt.shape, mode="bilinear", align_corners=False)[0, 0].sigmoid().numpy() > 0.5
                        ih = np.logical_and(ph, gt).sum()
                        hard_d[ptype].append(float(2.0 * ih / (ph.sum() + gt.sum())) if (ph.sum() + gt.sum()) > 0 else 1.0)
                        # Soft mask
                        ms = (w_soft[j].view(4, 1, 1) * exp_logits[j]).sum(dim=0, keepdim=True).unsqueeze(0)
                        ps = F.interpolate(ms, size=gt.shape, mode="bilinear", align_corners=False)[0, 0].sigmoid().numpy() > 0.5
                        is_ = np.logical_and(ps, gt).sum()
                        soft_d[ptype].append(float(2.0 * is_ / (ps.sum() + gt.sum())) if (ps.sum() + gt.sum()) > 0 else 1.0)
            finally:
                model.image_encoder._external_dynamic_gates = None
                model.mask_decoder.transformer._external_dynamic_gates = None

        per_mod[mod] = {
            p: {"hard": float(np.mean(hard_d[p])), "soft": float(np.mean(soft_d[p]))}
            for p in PROMPTS
        }
        router_accs[mod] = float(r_ok / max(r_tot, 1))

    macro = {
        p: {
            "hard": float(np.mean([per_mod[m][p]["hard"] for m in MODALITIES])),
            "soft": float(np.mean([per_mod[m][p]["soft"] for m in MODALITIES])),
        }
        for p in PROMPTS
    }
    return {
        "macro": macro,
        "per_mod": per_mod,
        "router_test_acc": float(np.mean(list(router_accs.values()))),
        "router_per_mod_acc": router_accs,
    }


def run_one_config(
    name: str,
    model,
    init_mat: torch.Tensor,
    fp_tr_all,
    y_tr_all,
    fps_va,
    all_tr,
    all_va,
    all_te,
    device: str,
    *,
    soft_routing_temp: float = 0.05,
    lr_gate: float = 0.002,
    router_hidden: int = 64,
    router_temp: float = 1.0,
    seed: int = 42,
    epochs: int = 4,
    steps_per_epoch: int = 150,
):
    """Train and evaluate one ModalityCHGBank-PE272 hyperparameter configuration."""
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)

    bank = ModalityCHGBank(
        num_prototypes=len(MODALITIES), dec_gates=128, hidden_dim=router_hidden, temp=router_temp
    ).to(device)
    with torch.no_grad():
        bank.gate_bank.copy_(init_mat)

    r_val_acc = train_frozen_router(bank, fp_tr_all, y_tr_all, fps_va, device, seed=seed)

    joint_tr_tagged, schedule = build_balanced_train_and_schedule(
        all_tr, target_per_mod=800, epochs=epochs, steps_per_epoch=steps_per_epoch, batch_size=4, seed=seed
    )
    opt = torch.optim.AdamW([{"params": [bank.gate_bank], "lr": lr_gate}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch, eta_min=lr_gate * 0.1)

    best_val = -1.0
    best_sd = {k: v.detach().cpu().clone() for k, v in bank.state_dict().items()}

    for ep_batches in schedule:
        bank.gate_bank.requires_grad_(True)
        bank.router.eval()
        for b_idx, ptype in ep_batches:
            chunk = [joint_tr_tagged[i] for i in b_idx]
            opt.zero_grad(set_to_none=True)
            imgs_b = normalize_batch(torch.stack([s["img_u8"] for _, s in chunk]), device)
            prompt_b = make_prompt_dict([s for _, s in chunk], ptype, device)
            labels_b = torch.stack([s["mask_512"] for _, s in chunk]).to(device=device, dtype=torch.float32)
            out_b, _, _, _, _ = bank.forward_segmote(
                model, imgs_b, prompt_b, test_mode=True, soft_routing_temp=soft_routing_temp
            )
            loss = per_image_dice_loss(out_b["masks"], labels_b)
            loss.backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                bank.gate_bank.clamp_(0.0, 1.0)

        v = eval_val_macro_3prompt(model, all_va, device, bank=bank, soft_routing_temp=soft_routing_temp, max_per_mod=80)
        if v["macro_3prompt_dice"] > best_val:
            best_val = v["macro_3prompt_dice"]
            best_sd = {k: v.detach().cpu().clone() for k, v in bank.state_dict().items()}

    bank.load_state_dict(best_sd)
    ev = eval_bank_5mod_fast(model, bank, all_te, device, soft_eval_temp=soft_routing_temp)
    elapsed = time.time() - t0
    m = ev["macro"]
    print(
        f"  [{name:22s}] ({elapsed:4.0f}s) r_acc={ev['router_test_acc']*100:.2f}% | "
        f"GT H/S={m['gt_bbox']['hard']*100:.2f}/{m['gt_bbox']['soft']*100:.2f} | "
        f"NB H/S={m['noisy_bbox']['hard']*100:.2f}/{m['noisy_bbox']['soft']*100:.2f} | "
        f"PT1 H/S={m['point_1']['hard']*100:.2f}/{m['point_1']['soft']*100:.2f}",
        flush=True,
    )
    return {
        "config": {
            "soft_routing_temp": soft_routing_temp,
            "lr_gate": lr_gate,
            "router_hidden": router_hidden,
            "router_temp": router_temp,
            "seed": seed,
        },
        "router_val_acc": r_val_acc,
        "best_val_3p": best_val,
        "elapsed_sec": round(elapsed, 1),
        **ev,
    }


def plot_robustness_figure(res: dict, base_macro: dict):
    """Plot a publication-grade 2x2 Hyperparameter Stability & Multi-Seed Robustness figure."""
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.6), facecolor="white")
    colors = {"gt_bbox": "#2563eb", "noisy_bbox": "#ea580c", "point_1": "#16a34a"}
    labels = {"gt_bbox": "GT Box", "noisy_bbox": "Noisy Box (±15%)", "point_1": "Single Point (1-pt)"}

    # Panel A: Soft-Routing Temperature tau
    ax = axes[0, 0]
    taus = [0.01, 0.02, 0.05, 0.10, 0.25, 0.50]
    x = np.arange(len(taus))
    for p in PROMPTS:
        ys_s = [res["sweep_soft_temp"][str(t)]["macro"][p]["soft"] * 100 for t in taus]
        ys_h = [res["sweep_soft_temp"][str(t)]["macro"][p]["hard"] * 100 for t in taus]
        ax.plot(x, ys_s, marker="o", lw=2.2, color=colors[p], label=f"{labels[p]} (Soft)")
        ax.plot(x, ys_h, marker="s", lw=1.4, ls="--", alpha=0.7, color=colors[p])
        ax.axhline(base_macro[p] * 100, color=colors[p], ls=":", lw=1.2, alpha=0.55)
    ax.set_xticks(x)
    ax.set_xticklabels([str(t) for t in taus], fontsize=9.5)
    ax.set_xlabel("2C Soft-Routing Temperature τ  (default = 0.05)", fontsize=10, fontweight="bold")
    ax.set_ylabel("5-Modality Macro Dice (%)", fontsize=10, fontweight="bold")
    ax.set_title("A. Sensitivity to 2C Soft-Routing Temperature τ", fontsize=11.5, fontweight="bold", pad=8)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5, loc="lower right")

    # Panel B: Gate Learning Rate lr_gate
    ax = axes[0, 1]
    lrs = [0.0005, 0.001, 0.002, 0.005, 0.01]
    x = np.arange(len(lrs))
    for p in PROMPTS:
        ys_s = [res["sweep_lr_gate"][str(lr)]["macro"][p]["soft"] * 100 for lr in lrs]
        ys_h = [res["sweep_lr_gate"][str(lr)]["macro"][p]["hard"] * 100 for lr in lrs]
        ax.plot(x, ys_s, marker="o", lw=2.2, color=colors[p], label=f"{labels[p]} (Soft)")
        ax.plot(x, ys_h, marker="s", lw=1.4, ls="--", alpha=0.7, color=colors[p])
        ax.axhline(base_macro[p] * 100, color=colors[p], ls=":", lw=1.2, alpha=0.55)
    ax.set_xticks(x)
    ax.set_xticklabels(["5e-4\n(0.25×)", "1e-3\n(0.5×)", "2e-3\n(1×)", "5e-3\n(2.5×)", "1e-2\n(5×)"], fontsize=9.2)
    ax.set_xlabel("CHG Gate Learning Rate  (default = 2e-3)", fontsize=10, fontweight="bold")
    ax.set_ylabel("5-Modality Macro Dice (%)", fontsize=10, fontweight="bold")
    ax.set_title("B. Sensitivity to CHG Gate Learning Rate (20× Span)", fontsize=11.5, fontweight="bold", pad=8)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5, loc="lower right")

    # Panel C: Router Hidden Dim & Router Temp
    ax = axes[1, 0]
    r_keys = ["h16", "h32", "h64", "h128", "t0.5", "t1.0", "t2.0", "t4.0"]
    r_labels = ["H=16", "H=32", "H=64*", "H=128", "T=0.5", "T=1.0*", "T=2.0", "T=4.0"]
    x = np.arange(len(r_keys))
    gt_vals = [res["sweep_router"][k]["macro"]["gt_bbox"]["soft"] * 100 for k in r_keys]
    nb_vals = [res["sweep_router"][k]["macro"]["noisy_bbox"]["soft"] * 100 for k in r_keys]
    pt_vals = [res["sweep_router"][k]["macro"]["point_1"]["soft"] * 100 for k in r_keys]
    acc_vals = [res["sweep_router"][k]["router_test_acc"] * 100 for k in r_keys]

    ax.plot(x[:4], gt_vals[:4], "o-", color=colors["gt_bbox"], lw=2.2, label="GT Box")
    ax.plot(x[4:], gt_vals[4:], "o-", color=colors["gt_bbox"], lw=2.2)
    ax.plot(x[:4], nb_vals[:4], "o-", color=colors["noisy_bbox"], lw=2.2, label="Noisy Box")
    ax.plot(x[4:], nb_vals[4:], "o-", color=colors["noisy_bbox"], lw=2.2)
    ax.plot(x[:4], pt_vals[:4], "o-", color=colors["point_1"], lw=2.2, label="Single Point")
    ax.plot(x[4:], pt_vals[4:], "o-", color=colors["point_1"], lw=2.2)
    ax.axvline(3.5, color="#94a3b8", ls="--", lw=1.2)
    ax2 = ax.twinx()
    ax2.bar(x, acc_vals, width=0.45, alpha=0.18, color="#6366f1", label="Router Acc (%)")
    ax2.set_ylim(85, 101.5)
    ax2.set_ylabel("5-Modality Routing Accuracy (%)", fontsize=9.5, color="#4338ca", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(r_labels, fontsize=9.0)
    ax.set_xlabel("Pre-Block-0 Router Hidden Dim (left) & Softmax Temp (right)", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("5-Modality Macro Dice (%)", fontsize=10, fontweight="bold")
    ax.set_title("C. Sensitivity to Modality Router Width & Temperature", fontsize=11.5, fontweight="bold", pad=8)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5, loc="lower left")

    # Panel D: 5-Seed Stability (Mean ± Std vs Baseline)
    ax = axes[1, 1]
    seeds = [7, 42, 123, 2024, 2025]
    x = np.arange(len(PROMPTS))
    w = 0.25
    b_vals = [base_macro[p] * 100 for p in PROMPTS]
    h_means, h_stds, s_means, s_stds = [], [], [], []
    for p in PROMPTS:
        hv = [res["sweep_seeds"][str(sd)]["macro"][p]["hard"] * 100 for sd in seeds]
        sv = [res["sweep_seeds"][str(sd)]["macro"][p]["soft"] * 100 for sd in seeds]
        h_means.append(np.mean(hv)); h_stds.append(np.std(hv))
        s_means.append(np.mean(sv)); s_stds.append(np.std(sv))

    bars0 = ax.bar(x - w, b_vals, w, label="Baseline", color="#94a3b8")
    bars1 = ax.bar(x, h_means, w, yerr=h_stds, capsize=5, label="Bank-PE272 Hard (5-seed)", color="#2563eb")
    bars2 = ax.bar(x + w, s_means, w, yerr=s_stds, capsize=5, label="Bank-PE272 Soft (5-seed)", color="#16a34a")
    for idx in range(len(PROMPTS)):
        ax.text(x[idx] - w, b_vals[idx] + 0.4, f"{b_vals[idx]:.2f}", ha="center", va="bottom", fontsize=8.4)
        ax.text(x[idx], h_means[idx] + h_stds[idx] + 0.4, f"{h_means[idx]:.2f}\n±{h_stds[idx]:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#1e3a8a")
        ax.text(x[idx] + w, s_means[idx] + s_stds[idx] + 0.4, f"{s_means[idx]:.2f}\n±{s_stds[idx]:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#14532d")
    ax.set_xticks(x)
    ax.set_xticklabels([labels[p] for p in PROMPTS], fontsize=10, fontweight="bold")
    ax.set_ylim(72, 96.5)
    ax.set_ylabel("5-Modality Macro Dice (%)", fontsize=10, fontweight="bold")
    ax.set_title("D. 5-Seed Reproducibility (Seeds: 7, 42, 123, 2024, 2025)", fontsize=11.5, fontweight="bold", pad=8)
    ax.legend(fontsize=8.6, loc="lower left")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Hyperparameter Stability & Multi-Seed Robustness of Core SegMoTE + ModalityCHGBank-PE272",
        fontsize=14.5, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.968])
    out_p = OUT_DIR / "fig_hparam_robustness.png"
    fig.savefig(out_p, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_p}", flush=True)


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"=== Running Hyperparameter Robustness Sweep on {device} ===", flush=True)

    pe_data = json.load(open(PE272_JSON))
    base_macro = {
        p: float(np.mean([pe_data["part_a_single_modality"][m]["baselines"][p]["dice"] for m in MODALITIES]))
        for p in PROMPTS
    }
    vecs_272 = {
        m: np.array(pe_data["part_a_single_modality"][m]["enc144_dec_all_pe128"]["canonical_272"], dtype=np.float32)
        for m in MODALITIES
    }
    init_mat = torch.tensor(np.stack([vecs_272[m] for m in MODALITIES], axis=0), dtype=torch.float32, device=device)

    all_tr, all_va, all_te = {}, {}, {}
    for mod in MODALITIES:
        tr, va, te = load_modality_splits(mod)
        all_tr[mod], all_va[mod], all_te[mod] = tr, va, te

    pretrain_path = REPO.parent / "SegMoTE-assets" / "checkpoints" / "segmote.pth"
    model = build_model(pretrain_path, device)
    reset_all_gates(model)
    model.image_encoder.enable_head_gates(dynamic=False)
    model.mask_decoder.transformer.enable_head_gates(scope="decoder_all_pe_128", dynamic=False)
    for p in model.parameters():
        p.requires_grad_(False)

    # Extract frozen Pre-Block-0 fingerprints once
    joint_tr_ref, _ = build_balanced_train_and_schedule(all_tr, target_per_mod=800, epochs=1, steps_per_epoch=1, seed=42)
    helper_bank = ModalityCHGBank(num_prototypes=len(MODALITIES), dec_gates=128).to(device)
    fp_tr_all, y_tr_all, fps_va = extract_all_fingerprints(model, helper_bank, joint_tr_ref, all_va, device)
    del helper_bank

    res = {
        "baseline_macro": base_macro,
        "sweep_soft_temp": {},
        "sweep_lr_gate": {},
        "sweep_router": {},
        "sweep_seeds": {},
    }

    # 1) Default reference run (reused across all 4 axes!)
    print("\n--- Axis 1: 2C Soft-Routing Temperature tau ---", flush=True)
    default_res = run_one_config(
        "default (tau=0.05)", model, init_mat, fp_tr_all, y_tr_all, fps_va, all_tr, all_va, all_te, device,
        soft_routing_temp=0.05, lr_gate=0.002, router_hidden=64, router_temp=1.0, seed=42,
    )
    res["sweep_soft_temp"]["0.05"] = default_res
    res["sweep_lr_gate"]["0.002"] = default_res
    res["sweep_router"]["h64"] = default_res
    res["sweep_router"]["t1.0"] = default_res
    res["sweep_seeds"]["42"] = default_res

    for tau in (0.01, 0.02, 0.10, 0.25, 0.50):
        res["sweep_soft_temp"][str(tau)] = run_one_config(
            f"tau={tau}", model, init_mat, fp_tr_all, y_tr_all, fps_va, all_tr, all_va, all_te, device,
            soft_routing_temp=tau,
        )

    print("\n--- Axis 2: CHG Gate Learning Rate ---", flush=True)
    for lr in (0.0005, 0.001, 0.005, 0.01):
        res["sweep_lr_gate"][str(lr)] = run_one_config(
            f"lr_gate={lr}", model, init_mat, fp_tr_all, y_tr_all, fps_va, all_tr, all_va, all_te, device,
            lr_gate=lr,
        )

    print("\n--- Axis 3: Pre-Block-0 Router Hidden Dim & Temperature ---", flush=True)
    for hdim in (16, 32, 128):
        res["sweep_router"][f"h{hdim}"] = run_one_config(
            f"router_h={hdim}", model, init_mat, fp_tr_all, y_tr_all, fps_va, all_tr, all_va, all_te, device,
            router_hidden=hdim,
        )
    for rtemp in (0.5, 2.0, 4.0):
        res["sweep_router"][f"t{rtemp}"] = run_one_config(
            f"router_T={rtemp}", model, init_mat, fp_tr_all, y_tr_all, fps_va, all_tr, all_va, all_te, device,
            router_temp=rtemp,
        )

    print("\n--- Axis 4: 5-Seed Reproducibility ---", flush=True)
    for sd in (7, 123, 2024, 2025):
        res["sweep_seeds"][str(sd)] = run_one_config(
            f"seed={sd}", model, init_mat, fp_tr_all, y_tr_all, fps_va, all_tr, all_va, all_te, device,
            seed=sd,
        )

    # Summary statistics (range & std across sweeps)
    summary = {}
    for axis_name, axis_dict in [
        ("soft_temp", res["sweep_soft_temp"]),
        ("lr_gate", res["sweep_lr_gate"]),
        ("router", res["sweep_router"]),
        ("seeds_5", res["sweep_seeds"]),
    ]:
        summary[axis_name] = {}
        for p in PROMPTS:
            hv = [v["macro"][p]["hard"] * 100 for v in axis_dict.values()]
            sv = [v["macro"][p]["soft"] * 100 for v in axis_dict.values()]
            summary[axis_name][p] = {
                "hard_mean": round(float(np.mean(hv)), 2),
                "hard_std": round(float(np.std(hv)), 2),
                "hard_range": [round(float(min(hv)), 2), round(float(max(hv)), 2)],
                "soft_mean": round(float(np.mean(sv)), 2),
                "soft_std": round(float(np.std(sv)), 2),
                "soft_range": [round(float(min(sv)), 2), round(float(max(sv)), 2)],
            }
    res["summary"] = summary
    res["elapsed_sec"] = round(time.time() - t0, 1)

    save_json(OUT_DIR / "results.json", res)
    plot_robustness_figure(res, base_macro)
    print(f"\n=== DONE Hyperparameter Robustness Sweep in {(time.time() - t0)/60:.1f} min ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
