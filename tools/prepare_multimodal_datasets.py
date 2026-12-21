"""Prepare 3 additional distinct medical imaging modalities for SegMoTE CHG experiments:
  1. CHAOS_CT_liver     (Abdominal CT, Hounsfield Units, patient-level split, from local CHAOS zip)
  2. BUSI_ultrasound    (Breast Ultrasound, grayscale acoustic speckle, from HuggingFace)
  3. Kvasir_SEG         (Colonoscopy Endoscopy Polyp, mucosal RGB, from HuggingFace)

All datasets are saved in SegMoTE's standard directory structure:
  outputs/datasets/<NAME>/
    images/*.png
    labels/<stem>.(1, H, W, 1).npz
    dataset.json   (with training, validation, test splits and labels dict)
"""

import io
import json
import random
import re
import zipfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pydicom
from huggingface_hub import snapshot_download
from PIL import Image
from scipy import sparse

REPO = Path(__file__).resolve().parents[1]
DATASETS_DIR = REPO / "outputs" / "datasets"
RAW_DIR = DATASETS_DIR / "raw_downloads"


def save_mask_npz(mask_u8: np.ndarray, out_dir: Path, stem: str) -> str:
    """Save binary mask (H, W) as SegMoTE's sparse (1, H, W, 1) .npz format."""
    h, w = mask_u8.shape
    bin_mask = (mask_u8 > 0).astype(np.uint8)
    arr = bin_mask.reshape(1, h, w, 1)
    sp = sparse.csr_matrix(arr.reshape(1, -1))
    shape_tag = f"(1, {h}, {w}, 1)"
    fname = f"{stem}.{shape_tag}.npz"
    sparse.save_npz(out_dir / fname, sp)
    return fname


def prepare_chaos_ct():
    out_dir = DATASETS_DIR / "CHAOS_CT_liver"
    manifest_path = out_dir / "dataset.json"
    if manifest_path.exists():
        d = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(f"[SKIP] CHAOS_CT_liver exists: {len(d['training'])} tr / {len(d['validation'])} val / {len(d['test'])} test", flush=True)
        return

    zip_path = DATASETS_DIR / "CHAOS" / "CHAOS_Train_Sets.zip"
    assert zip_path.exists(), f"Missing {zip_path}"
    img_dir = out_dir / "images"
    lbl_dir = out_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    print("Preparing CHAOS_CT_liver from CHAOS_Train_Sets.zip...", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        cases = sorted(
            {m.group(1) for n in names if (m := re.match(r"Train_Sets/CT/(\d+)/", n))},
            key=lambda x: int(x),
        )
        print(f"  Found {len(cases)} CT patients: {cases}", flush=True)

        # Strict patient-level split: 12 train / 4 val / 4 test
        rng = random.Random(42)
        shuffled = list(cases)
        rng.shuffle(shuffled)
        test_cases = set(shuffled[:4])
        val_cases = set(shuffled[4:8])
        train_cases = set(shuffled[8:])

        splits = {"training": [], "validation": [], "test": []}
        for case in cases:
            dcm_files = sorted(
                n for n in names if n.startswith(f"Train_Sets/CT/{case}/DICOM_anon/") and n.lower().endswith(".dcm")
            )
            gt_files = sorted(
                n for n in names if n.startswith(f"Train_Sets/CT/{case}/Ground/") and n.lower().endswith(".png")
            )
            assert len(dcm_files) == len(gt_files), f"CT case {case}: {len(dcm_files)} dcm vs {len(gt_files)} gt"

            # Sort DICOMs by InstanceNumber to guarantee exact slice pairing with liver_GT_XXX.png
            dcm_with_inst = []
            for dcm_name in dcm_files:
                raw_bytes = zf.read(dcm_name)
                ds = pydicom.dcmread(io.BytesIO(raw_bytes))
                inst = int(getattr(ds, "InstanceNumber", 0))
                dcm_with_inst.append((inst, dcm_name, ds))
            dcm_with_inst.sort(key=lambda t: (t[0], t[1]))

            # Keep positive liver slices (subsample step=2 for very dense thin-slice CT to keep balanced ~1200 slices)
            pos_pairs = []
            for idx, (_, dcm_name, ds) in enumerate(dcm_with_inst):
                gt_name = gt_files[idx]
                gt_arr = np.array(Image.open(io.BytesIO(zf.read(gt_name))).convert("L"))
                if int((gt_arr > 0).sum()) >= 64:
                    pos_pairs.append((idx, ds, gt_arr))

            # Subsample evenly if patient has > 80 positive slices so no single patient dominates
            if len(pos_pairs) > 80:
                step = max(1, len(pos_pairs) // 60)
                pos_pairs = pos_pairs[::step]

            split_name = "test" if case in test_cases else ("validation" if case in val_cases else "training")
            for idx, ds, gt_arr in pos_pairs:
                hu = ds.pixel_array.astype(np.float32) * float(getattr(ds, "RescaleSlope", 1.0)) + float(getattr(ds, "RescaleIntercept", 0.0))
                # Standard abdominal soft-tissue CT window: [-160, +240] HU -> [0, 255]
                win = np.clip((hu + 160.0) / 400.0, 0.0, 1.0)
                img_u8 = (win * 255.0).round().astype(np.uint8)
                stem = f"CHAOS_CT_{case}_s{idx:03d}"
                img_rel = f"images/{stem}.png"
                Image.fromarray(img_u8).save(out_dir / img_rel)
                lbl_fname = save_mask_npz(gt_arr, lbl_dir, stem)
                splits[split_name].append({
                    "image": img_rel,
                    "label": f"labels/{lbl_fname}",
                    "case": case,
                })

    manifest = {
        "name": "CHAOS official labeled CT, liver",
        "modality": "CT",
        "preprocessing": "Abdominal soft-tissue CT window [-160, 240] HU scaled to uint8 PNG. Positive liver slices (>=64 px).",
        "labels": {"0": "background", "1": "liver"},
        "split": {
            "unit": "patient",
            "random_seed": 42,
            "train_cases": sorted(train_cases, key=int),
            "val_cases": sorted(val_cases, key=int),
            "test_cases": sorted(test_cases, key=int),
        },
        **splits,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"  [DONE] CHAOS_CT_liver: {len(splits['training'])} tr / {len(splits['validation'])} val / {len(splits['test'])} test",
        flush=True,
    )


def prepare_busi():
    out_dir = DATASETS_DIR / "BUSI_ultrasound"
    manifest_path = out_dir / "dataset.json"
    if manifest_path.exists():
        d = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(f"[SKIP] BUSI_ultrasound exists: {len(d['training'])} tr / {len(d['validation'])} val / {len(d['test'])} test", flush=True)
        return

    print("Downloading BUSI Breast Ultrasound from HuggingFace...", flush=True)
    local_repo = Path(
        snapshot_download(
            repo_id="theshoaibme/panorgan-busi-breast-ultrasound",
            repo_type="dataset",
            local_dir=str(RAW_DIR / "hf_busi"),
            allow_patterns=["benign/*.png", "malignant/*.png"],
        )
    )

    img_dir = out_dir / "images"
    lbl_dir = out_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    by_class = {"benign": [], "malignant": []}
    for cls in ("benign", "malignant"):
        cls_dir = local_repo / cls
        if not cls_dir.exists():
            continue
        base_imgs = sorted(p for p in cls_dir.glob("*.png") if "_mask" not in p.stem)
        for img_p in base_imgs:
            mask_files = sorted(cls_dir.glob(f"{img_p.stem}_mask*.png"))
            if not mask_files:
                continue
            with Image.open(img_p) as im:
                im_rgb = im.convert("RGB")
                w, h = im_rgb.size
            comb = np.zeros((h, w), dtype=np.uint8)
            for mp in mask_files:
                with Image.open(mp) as m_im:
                    m_arr = np.array(m_im.convert("L"))
                    if m_arr.shape != (h, w):
                        m_arr = np.array(m_im.convert("L").resize((w, h), Image.Resampling.NEAREST))
                    comb = np.maximum(comb, (m_arr > 0).astype(np.uint8) * 255)
            if int((comb > 0).sum()) < 32:
                continue
            clean_stem = re.sub(r"[^a-zA-Z0-9_]+", "_", img_p.stem).strip("_")
            img_rel = f"images/{clean_stem}.png"
            im_rgb.save(out_dir / img_rel)
            lbl_fname = save_mask_npz(comb, lbl_dir, clean_stem)
            by_class[cls].append({
                "image": img_rel,
                "label": f"labels/{lbl_fname}",
                "diagnosis": cls,
            })

    # Stratified split: 65% train / 15% val / 20% test
    rng = random.Random(42)
    splits = {"training": [], "validation": [], "test": []}
    for cls, items in by_class.items():
        rng.shuffle(items)
        n = len(items)
        n_test = max(1, int(round(n * 0.20)))
        n_val = max(1, int(round(n * 0.15)))
        splits["test"].extend(items[:n_test])
        splits["validation"].extend(items[n_test:n_test + n_val])
        splits["training"].extend(items[n_test + n_val:])

    manifest = {
        "name": "BUSI Breast Ultrasound Segmentation (benign + malignant)",
        "modality": "Ultrasound",
        "source": "huggingface:theshoaibme/panorgan-busi-breast-ultrasound",
        "labels": {"0": "background", "1": "breast lesion"},
        "split": {"stratified_by": "diagnosis", "random_seed": 42},
        **splits,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"  [DONE] BUSI_ultrasound: {len(splits['training'])} tr / {len(splits['validation'])} val / {len(splits['test'])} test",
        flush=True,
    )


def _extract_pil_from_cell(cell):
    if isinstance(cell, dict):
        if cell.get("bytes") is not None:
            return Image.open(io.BytesIO(cell["bytes"]))
        if cell.get("path") is not None:
            return Image.open(cell["path"])
    if isinstance(cell, (bytes, bytearray)):
        return Image.open(io.BytesIO(cell))
    raise ValueError(f"Unsupported parquet image cell type: {type(cell)}")


def prepare_kvasir():
    out_dir = DATASETS_DIR / "Kvasir_SEG"
    manifest_path = out_dir / "dataset.json"
    if manifest_path.exists():
        d = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(f"[SKIP] Kvasir_SEG exists: {len(d['training'])} tr / {len(d['validation'])} val / {len(d['test'])} test", flush=True)
        return

    print("Downloading Kvasir-SEG Endoscopy Polyp from HuggingFace...", flush=True)
    local_repo = Path(
        snapshot_download(
            repo_id="kowndinya23/Kvasir-SEG",
            repo_type="dataset",
            local_dir=str(RAW_DIR / "hf_kvasir"),
            allow_patterns=["data/*.parquet"],
        )
    )

    img_dir = out_dir / "images"
    lbl_dir = out_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    all_items = []
    parquets = sorted((local_repo / "data").glob("*.parquet"))
    idx_counter = 0
    for pq_path in parquets:
        tbl = pq.read_table(pq_path)
        cols = tbl.column_names
        print(f"  Reading {pq_path.name} ({tbl.num_rows} rows, cols={cols})", flush=True)
        img_col = next(c for c in cols if "img" in c.lower() or "image" in c.lower())
        msk_col = next(c for c in cols if any(tok in c.lower() for tok in ("mask", "label", "seg", "annot")))
        rows = tbl.to_pylist()
        split_tag = "val_src" if "val" in pq_path.stem.lower() else "train_src"
        for row in rows:
            im = _extract_pil_from_cell(row[img_col]).convert("RGB")
            mk = _extract_pil_from_cell(row[msk_col]).convert("L")
            if mk.size != im.size:
                mk = mk.resize(im.size, Image.Resampling.NEAREST)
            mk_arr = (np.array(mk) > 127).astype(np.uint8) * 255
            if int((mk_arr > 0).sum()) < 32:
                continue
            stem = f"kvasir_{idx_counter:04d}"
            idx_counter += 1
            img_rel = f"images/{stem}.png"
            im.save(out_dir / img_rel)
            lbl_fname = save_mask_npz(mk_arr, lbl_dir, stem)
            all_items.append((split_tag, {"image": img_rel, "label": f"labels/{lbl_fname}"}))

    # Clean 70% train / 10% val / 20% test split (or use val_src as test if ~200)
    val_src = [x for tag, x in all_items if tag == "val_src"]
    train_src = [x for tag, x in all_items if tag == "train_src"]
    rng = random.Random(42)
    if 100 <= len(val_src) <= 300 and len(train_src) >= 400:
        rng.shuffle(train_src)
        n_val = max(1, int(round(len(train_src) * 0.15)))
        splits = {
            "training": train_src[n_val:],
            "validation": train_src[:n_val],
            "test": val_src,
        }
    else:
        flat = [x for _, x in all_items]
        rng.shuffle(flat)
        n = len(flat)
        n_test = int(round(n * 0.20))
        n_val = int(round(n * 0.10))
        splits = {
            "test": flat[:n_test],
            "validation": flat[n_test:n_test + n_val],
            "training": flat[n_test + n_val:],
        }

    manifest = {
        "name": "Kvasir-SEG Colonoscopy Polyp Segmentation",
        "modality": "Endoscopy",
        "source": "huggingface:kowndinya23/Kvasir-SEG",
        "labels": {"0": "background", "1": "polyp"},
        "split": {"random_seed": 42},
        **splits,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"  [DONE] Kvasir_SEG: {len(splits['training'])} tr / {len(splits['validation'])} val / {len(splits['test'])} test",
        flush=True,
    )


if __name__ == "__main__":
    prepare_chaos_ct()
    prepare_busi()
    prepare_kvasir()
    print("\nALL 3 NEW MODALITIES PREPARED SUCCESSFULLY!", flush=True)
