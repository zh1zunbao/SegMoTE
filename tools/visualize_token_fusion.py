"""Plot SegMoTE features and token mask agreement on three ISIC2016 test images."""

import argparse
import json
from pathlib import Path
import random
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from checkpoint_utils import load_model_state
from data_loader import build_concat_dataset, test_collate_fn
from model import SegMoTE
from segment_anything import sam_model_registry


def select_cases(comparison):
    ranked = []
    for row in comparison["per_image"]:
        metrics = row.get("metrics", row)
        delta = metrics["dirichlet"]["dice"] - metrics["router"]["dice"]
        ranked.append((delta, Path(row["image"]).name))
    ranked.sort()
    if len(ranked) < 3 or len({image for _, image in ranked}) != len(ranked):
        raise ValueError("Expected comparison metrics for at least three distinct images")
    return zip(("Largest Dice gain", "Largest Dice drop", "Median Dice change"),
               (ranked[-1], ranked[0], ranked[len(ranked) // 2]))


@torch.inference_mode()
def capture_forward(model, image, prompt, mode, seed):
    captured = {}

    def save_output(name):
        def hook(module, inputs, output):
            captured[name] = output
        return hook

    decoder = model.mask_decoder
    branches = ("expert_embedding_encoder", "compress_vit_feat", "expert_feature_fusion")
    handles = [getattr(decoder, name).register_forward_hook(save_output(name)) for name in branches]
    handles.append(decoder.register_forward_hook(save_output("decoder")))
    try:
        model.token_fusion = mode
        torch.manual_seed(seed)
        outputs, _, router_index = model(image, prompt)
    finally:
        for handle in handles:
            handle.remove()

    # Preserve the addition order in MaskDecoder.predict_masks.
    encoder_features = captured["expert_embedding_encoder"] + captured["compress_vit_feat"]
    embedding = captured["expert_feature_fusion"] + encoder_features
    return outputs, embedding, router_index.item(), captured["decoder"][0]


def correlation(probabilities, roi=None):
    pixels = probabilities.reshape(probabilities.shape[0], -1).astype(np.float64)
    if roi is not None:
        pixels = pixels[:, roi.ravel()]
    if pixels.shape[1] < 2:
        return np.full((pixels.shape[0], pixels.shape[0]), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.corrcoef(pixels)


def mask_metrics(logits, label):
    predicted = F.interpolate(logits, size=label.shape[-2:], mode="bilinear", align_corners=False).sigmoid() > 0.5
    label = label > 0
    intersection = torch.logical_and(predicted, label).sum().item()
    union = torch.logical_or(predicted, label).sum().item()
    return {"dice": 2 * intersection / (predicted.sum().item() + label.sum().item()), "iou": intersection / union}


def evaluate_case(model, item, case, source_delta, seed):
    batch = test_collate_fn([item])
    image_path = Path(batch["image_root"][0])
    prompt = {"bboxes": batch["gt_prompt"]["bboxes"]}
    before, before_feature, router_index, _ = capture_forward(model, batch["image"], prompt, "router", seed)
    after, after_feature, after_router_index, decoder = capture_forward(model, batch["image"], prompt, "dirichlet", seed)
    if router_index != after_router_index:
        raise RuntimeError(f"Router index changed between forwards for {image_path.name}")

    expert_logits = decoder["expert_logits"].float()
    expert_probabilities = expert_logits.sigmoid()
    scores = decoder["token_scores"].float()
    alpha = 1.0 + F.softplus(scores)
    weights = alpha / alpha.sum(dim=1, keepdim=True)
    mixer_probability = (weights[:, :, None, None] * expert_probabilities).sum(dim=1, keepdim=True)
    torch.testing.assert_close(before["low_res_masks"], expert_logits[:, router_index:router_index + 1], rtol=0, atol=0)
    torch.testing.assert_close(after["low_res_masks"], mixer_probability.logit(eps=torch.finfo(torch.float32).eps),
                               rtol=0, atol=0)

    feature_diff = after_feature - before_feature
    feature_maxdiff = feature_diff.abs().max().item()
    if feature_maxdiff != 0.0:
        raise RuntimeError(f"Expected identical shared decoder features for {image_path.name}, got {feature_maxdiff:g}")
    feature_maps = [feature[0].square().mean(dim=0).sqrt().numpy()
                    for feature in (before_feature, after_feature, feature_diff)]
    probabilities = expert_probabilities[0].numpy()
    mask = batch["label"] > 0
    foreground = F.interpolate(mask.float(), size=probabilities.shape[-2:], mode="nearest-exact")[0, 0].numpy() > 0
    all_correlation = correlation(probabilities)
    foreground_correlation = correlation(probabilities, foreground)
    router_metrics = mask_metrics(before["masks"], batch["ori_label"])
    dirichlet_metrics = mask_metrics(after["masks"], batch["ori_label"])
    dice_delta = dirichlet_metrics["dice"] - router_metrics["dice"]
    if not np.isclose(dice_delta, source_delta, atol=1e-5, rtol=0):
        raise RuntimeError(f"Recomputed Dice change {dice_delta:g} disagrees with {source_delta:g} for {image_path.name}")

    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert("RGB").resize(mask.shape[-2:][::-1], Image.Resampling.NEAREST))
    report = {
        "image": image_path.name,
        "selection": case,
        "gt_bbox_xyxy_at_input_size": prompt["bboxes"][0].tolist(),
        "router": router_metrics,
        "dirichlet": dirichlet_metrics,
        "dice_delta_dirichlet_minus_router": dice_delta,
        "source_dice_delta_dirichlet_minus_router": source_delta,
        "feature_shape_chw": list(before_feature.shape[1:]),
        "feature_max_abs_difference": feature_maxdiff,
        "router_selected_token_1_based": router_index + 1,
        "routing_scores": scores[0].tolist(),
        "dirichlet_alpha": alpha[0].tolist(),
        "dirichlet_weights": weights[0].tolist(),
        "pearson_all_decoder_pixels": all_correlation.tolist(),
        "pearson_gt_foreground_decoder_pixels": foreground_correlation.tolist(),
        "gt_foreground_decoder_pixel_count": int(foreground.sum()),
    }
    maps = (rgb, mask[0, 0].numpy(), feature_maps, probabilities,
            before["masks"][0, 0].sigmoid().numpy(), after["masks"][0, 0].sigmoid().numpy(), all_correlation)
    return report, maps


def plot_case(report, maps, output_path, feature_limit, difference_limit):
    rgb, mask, features, experts, before, after, matrix = maps
    fig = plt.figure(figsize=(13.2, 10.0), facecolor="white")
    grid = fig.add_gridspec(3, 6, width_ratios=(1, 1, 1, 0.055, 1, 0.055),
                           left=0.045, right=0.945, bottom=0.115, top=0.86, wspace=0.23, hspace=0.23)
    axes = [[fig.add_subplot(grid[row, col]) for col in (0, 1, 2, 4)] for row in range(3)]

    def show(ax, data, title, **kwargs):
        layer = ax.imshow(data, interpolation="nearest", **kwargs)
        ax.set_title(title, fontsize=11, pad=7)
        ax.set_axis_off()
        return layer

    show(axes[0][0], rgb, "Image and GT outline")
    axes[0][0].contour(mask, levels=[0.5], colors=["#00e6ed"], linewidths=1.1)
    for axis, feature, title in zip(axes[0][1:], features,
                                     ("Router feature RMS", "Dirichlet feature RMS", "RMS of feature change")):
        feature_layer = show(axis, feature, title, cmap="magma", vmin=0, vmax=feature_limit)
    feature_bar = fig.colorbar(feature_layer, cax=fig.add_subplot(grid[0, 5]))
    feature_bar.set_label("Channel RMS", fontsize=9)

    probabilities = {"cmap": "viridis", "vmin": 0, "vmax": 1}
    for idx, (ax, expert, weight) in enumerate(zip(axes[1], experts, report["dirichlet_weights"]), start=1):
        selected = " • router pick" if idx == report["router_selected_token_1_based"] else ""
        probability_layer = show(ax, expert, f"Token {idx}  ·  {weight:.2%}{selected}", **probabilities)
    probability_bar = fig.colorbar(probability_layer, cax=fig.add_subplot(grid[1, 5]), ticks=[0, 0.5, 1])
    probability_bar.set_label("Foreground probability", fontsize=9)

    show(axes[2][0], before, "Router output", **probabilities)
    show(axes[2][1], after, "Dirichlet output", **probabilities)
    difference_layer = show(axes[2][2], after - before, "Probability change (Dirichlet − router)",
                            cmap="RdBu_r", vmin=-difference_limit, vmax=difference_limit)
    fig.colorbar(difference_layer, cax=fig.add_subplot(grid[2, 3]),
                 ticks=[-difference_limit, 0, difference_limit], format="%.2f")

    axis = axes[2][3]
    correlation_layer = axis.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    axis.set_title("Token mask Pearson r", fontsize=11, pad=7)
    tokens = [f"T{idx + 1}" for idx in range(len(matrix))]
    axis.set_xticks(range(len(tokens)), tokens)
    axis.set_yticks(range(len(tokens)), tokens)
    axis.tick_params(length=0, labelsize=9)
    for row, column in np.ndindex(matrix.shape):
        value = matrix[row, column]
        axis.text(column, row, f"{value:.3f}", ha="center", va="center",
                  color="white" if abs(value) > 0.65 else "#111827", fontsize=10)
    fig.colorbar(correlation_layer, cax=fig.add_subplot(grid[2, 5]), ticks=[-1, 0, 1])

    name = Path(report["image"]).stem
    fig.text(0.045, 0.956, f"{name}  |  {report['selection']}", fontsize=20, weight="bold")
    fig.text(0.045, 0.923, "ISIC 2016 test set  ·  512 × 512 input  ·  Ground-truth bounding box", fontsize=11)
    fig.text(0.045, 0.897,
             f"Original-resolution Dice   {report['router']['dice']:.4f} → {report['dirichlet']['dice']:.4f}  "
             f"({report['dice_delta_dirichlet_minus_router']:+.4f})     |     "
             f"Max absolute feature change   {report['feature_max_abs_difference']:g}", fontsize=11)
    fig.text(0.045, 0.060, "Feature maps show per-pixel channel RMS of the shared decoder embedding. "
             "Token labels show Dirichlet mixture weights.", fontsize=10)
    fig.text(0.045, 0.035, "Pearson r compares the four shared-model mask probabilities over all decoder pixels. "
             "The coefficients are descriptive and the pixels are spatially dependent.", fontsize=10)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main():
    assets = REPO.parent / "SegMoTE-assets"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=assets / "dataset")
    parser.add_argument("--sam-checkpoint", type=Path, default=assets / "checkpoints/sam_b.pth")
    parser.add_argument("--segmote-checkpoint", type=Path, default=assets / "checkpoints/segmote.pth")
    parser.add_argument("--comparison", type=Path, default=REPO / "outputs/isic2016_token_comparison.json")
    parser.add_argument("--output-dir", type=Path, default=REPO / "outputs/isic2016_token_heatmaps")
    args = parser.parse_args()
    args.image_size = 512
    seed = 42
    threads = 4
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)

    comparison = json.loads(args.comparison.read_text(encoding="utf-8"))
    cases = list(select_cases(comparison))
    dataset = build_concat_dataset(args, args.data_dir, ["ISIC2016"], test_mode=True, mask_num=None).datasets[0]
    test_index = {Path(item["image"]).name: idx for idx, item in enumerate(dataset.datalist)}
    comparison_images = {Path(row["image"]).name for row in comparison["per_image"]}
    if comparison_images != test_index.keys():
        raise ValueError("Comparison images do not match the ISIC2016 test manifest")

    model = SegMoTE(sam_model_registry["vit_b"](args), test_mode=True, load_text_tokenizer=False)
    checkpoint = torch.load(args.segmote_checkpoint, map_location="cpu", weights_only=False)
    load_model_state(model, checkpoint.get("model_state_dict", checkpoint))
    del checkpoint
    model.eval()
    results = []
    for case, (delta, image) in cases:
        item = dataset[test_index[image]]
        if Path(item["image_root"][0]).name != image:
            raise RuntimeError(f"Dataset replaced requested image {image}")
        report, maps = evaluate_case(model, item, case, delta, seed)
        print(f"{image}  Dice {report['router']['dice']:.6f} → {report['dirichlet']['dice']:.6f}  "
              f"feature max |Δ| {report['feature_max_abs_difference']:g}", flush=True)
        results.append((report, maps))

    feature_limit = max(float(feature.max()) for _, maps in results for feature in maps[2]) or 1.0
    difference_limit = max(float(np.abs(maps[5] - maps[4]).max()) for _, maps in results) or 1.0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for report, maps in results:
        filename = f"{Path(report['image']).stem}.png"
        plot_case(report, maps, args.output_dir / filename, feature_limit, difference_limit)
        report["panel"] = filename

    summary = {
        "dataset": "ISIC2016 Task 1 official test set",
        "test_set_count": len(dataset),
        "comparison_file": str(args.comparison),
        "case_selection": "Largest gain, largest drop, and median Dirichlet minus router Dice change",
        "prompt": "ground-truth bounding box",
        "image_size": args.image_size,
        "seed": seed,
        "device": "cpu",
        "threads": threads,
        "sam_checkpoint": str(args.sam_checkpoint),
        "segmote_checkpoint": str(args.segmote_checkpoint),
        "feature": "Shared mask decoder expert_embedding reconstructed from three forward hooks. "
                   "The feature heatmaps show channel RMS and the change map shows the channel RMS of the tensor difference.",
        "correlation": "Descriptive spatial Pearson r of the four token mask probabilities on the native decoder grid. "
                       "Each token uses the shared decoder embedding, and pixels are spatially dependent. "
                       "The foreground ROI is the ground-truth mask resampled to the decoder grid.",
        "feature_heatmap_limits": [0, feature_limit],
        "probability_difference_limits": [-difference_limit, difference_limit],
        "per_image": [report for report, _ in results],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved panels and summary to {args.output_dir}")


if __name__ == "__main__":
    main()
