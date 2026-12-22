#!/usr/bin/env python3
"""
Hyperion Benchmark Evaluation CLI
=================================
Runs the released style-transfer metrics over a benchmark split and writes one CSV
row per (content, style) pair plus an averaged summary.

The test set shipped in ``benchmark/`` contains:
  - ``benchmark/sty/``: 40 style references + ``manifest.json`` (T2I uses 39; style 04 excluded)
  - ``benchmark/cnt/``: 20 content references (I2I uses 00, 04, 08, 12, 17)

Own metrics (always available, no extra weights):
  - STM (Style-Texture Match)
  - Texture Energy
  - Orientation Coherence
  - SCH (needs CSD + CLIP-I)

Optional metrics:
  - CSD / SCH with ``--csd_weights``
  - CLIP-T / CLIP-I with ``--clip`` (OpenCLIP ViT-B/32)
  - LPIPS with ``--lpips``
  - DINO-Style and DINO Layout Leakage with ``--dino``
  - VGG-19 Gram distance with ``--gram``

Usage:
    # I2I: 8 styles x 5 contents = 40 pairs, files named cnt00_sty27.png
    python scripts/eval_benchmark.py \
        --set i2i \
        --pred_dir outputs/i2i \
        --template "cnt{cnt}_sty{sty}.png" \
        --clip --save_csv results/i2i_benchmark.csv

    # T2I: 39 styles, files named sty27.png
    python scripts/eval_benchmark.py \
        --set t2i \
        --pred_dir outputs/t2i \
        --prompt "A panda eat bamboo" \
        --clip --dino
"""

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hyperion.metrics.sch import compute_style_content_harmonic
from hyperion.metrics.stm import compute_style_texture_match
from hyperion.metrics.texture import compute_orientation_coherence, compute_texture_energy

DEFAULT_I2I_STYLES = "00,10,14,20,27,28,33,38"
DEFAULT_I2I_CONTENTS = "00,04,08,12,17"
DEFAULT_TEMPLATES = {
    "i2i": "cnt{cnt}_sty{sty}.png",
    "t2i": "sty{sty}.png",
}

BASE_FIELDS = [
    "cnt_id",
    "sty_id",
    "output",
    "status",
    "STM",
    "Texture_Energy",
    "Orientation_Coherence",
]
OPTIONAL_FIELDS = [
    "CSD",
    "CLIP-T",
    "CLIP-I",
    "SCH",
    "LPIPS",
    "DINO_Style",
    "DINO_Layout_Leakage",
    "Gram_Distance",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a style-transfer benchmark split with Hyperion metrics"
    )
    parser.add_argument("--pred_dir", type=str, required=True,
                        help="Directory containing generated images")
    parser.add_argument("--data_root", type=str, default=str(REPO_ROOT / "benchmark"),
                        help="Benchmark root containing sty/ and cnt/ (default: benchmark/)")
    parser.add_argument("--set", dest="split", choices=["i2i", "t2i"], default="i2i",
                        help="Benchmark split (default: i2i)")
    parser.add_argument("--template", type=str, default=None,
                        help="Output filename template using {cnt} and {sty} "
                             "(default: cnt{cnt}_sty{sty}.png for i2i, sty{sty}.png for t2i)")
    parser.add_argument("--styles", type=str, default=None,
                        help="Comma-separated style IDs, or 'all' "
                             f"(default i2i: {DEFAULT_I2I_STYLES}; default t2i: all except 04)")
    parser.add_argument("--contents", type=str, default=None,
                        help="Comma-separated content IDs, or 'all' "
                             f"(default i2i: {DEFAULT_I2I_CONTENTS}; ignored for t2i)")
    parser.add_argument("--prompt", type=str, default="masterpiece",
                        help="Text prompt used for CLIP-T (default: masterpiece)")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Computation device (default: cuda, falls back to cpu)")
    parser.add_argument("--csd_weights", type=str, default=None,
                        help="Path to the CSD-CLIP checkpoint (enables CSD and SCH)")
    parser.add_argument("--csd_repo", type=str, default=None,
                        help="Path to a haofanwang/CSD_Score checkout; loads its "
                             "models/checkpoint.pth and models/ViT-L-14.pt")
    parser.add_argument("--clip", action="store_true",
                        help="Enable CLIP-T / CLIP-I (requires open_clip_torch)")
    parser.add_argument("--lpips", action="store_true",
                        help="Enable LPIPS content distance (requires lpips)")
    parser.add_argument("--dino", action="store_true",
                        help="Enable DINO-Style and DINO Layout Leakage (requires timm)")
    parser.add_argument("--gram", action="store_true",
                        help="Enable VGG-19 Gram distance (requires torchvision weights)")
    parser.add_argument("--save_csv", type=str, default=None,
                        help="CSV output path (default: results/benchmark_<split>.csv)")
    parser.add_argument("--save_json", type=str, default=None,
                        help="Optional JSON summary path")
    parser.add_argument("--strict", action="store_true",
                        help="Exit non-zero if any expected output image is missing")
    return parser.parse_args()


def parse_ids(value: Optional[str]) -> Optional[List[str]]:
    if value is None or value.strip().lower() == "all":
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def resolve_styles(args: argparse.Namespace, style_dir: Path) -> List[str]:
    requested = parse_ids(args.styles)
    if requested is not None:
        return requested
    if args.styles is not None and args.styles.strip().lower() == "all":
        ids = sorted(path.stem for path in style_dir.glob("*.png"))
        return [sid for sid in ids if args.split != "t2i" or sid != "04"]
    if args.split == "t2i":
        ids = sorted(path.stem for path in style_dir.glob("*.png"))
        return [sid for sid in ids if sid != "04"]
    return parse_ids(DEFAULT_I2I_STYLES) or []


def resolve_contents(args: argparse.Namespace, content_dir: Path) -> List[str]:
    if args.split == "t2i":
        return [""]
    requested = parse_ids(args.contents)
    if requested is not None:
        return requested
    if args.contents is not None and args.contents.strip().lower() == "all":
        return sorted(path.stem for path in content_dir.glob("*.png"))
    return parse_ids(DEFAULT_I2I_CONTENTS) or []


def init_clip(device: str):
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
    model = model.to(device).eval()
    return model, open_clip.get_tokenizer("ViT-B-32")


def init_lpips(device: str):
    import lpips

    return lpips.LPIPS(net="alex").to(device).eval()


def init_dino(device: str):
    import timm

    return timm.create_model(
        "vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0
    ).to(device).eval()


def init_gram(device: str):
    from torchvision.models import VGG19_Weights, vgg19

    features = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features.to(device).eval()
    for parameter in features.parameters():
        parameter.requires_grad_(False)
    return features


def _tensor_for_lpips(path: Path, device: str):
    import torchvision.transforms.functional as TF

    image = Image.open(path).convert("RGB").resize((512, 512), Image.BICUBIC)
    return (TF.to_tensor(image) * 2.0 - 1.0).unsqueeze(0).to(device)


def _tensor_for_dino(path: Path, device: str):
    import torch
    import torch.nn.functional as F
    import torchvision.transforms.functional as TF

    image = Image.open(path).convert("RGB")
    tensor = TF.to_tensor(image).unsqueeze(0).to(device)
    tensor = F.interpolate(tensor, size=(518, 518), mode="bilinear", align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    return (tensor - mean) / std


def _tensor_for_gram(path: Path, device: str):
    import torch
    import torch.nn.functional as F
    import torchvision.transforms.functional as TF

    image = Image.open(path).convert("RGB")
    tensor = TF.to_tensor(image).unsqueeze(0).to(device)
    tensor = F.interpolate(tensor, size=(224, 224), mode="bilinear", align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    return (tensor - mean) / std


def main() -> None:
    args = parse_args()

    import torch

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] CUDA unavailable, falling back to cpu")
        device = "cpu"

    data_root = Path(args.data_root)
    style_dir = data_root / "sty"
    content_dir = data_root / "cnt"
    pred_dir = Path(args.pred_dir)
    if not pred_dir.is_dir():
        raise SystemExit(f"pred_dir not found: {pred_dir}")
    if not style_dir.is_dir():
        raise SystemExit(f"style directory not found: {style_dir}")

    styles = resolve_styles(args, style_dir)
    contents = resolve_contents(args, content_dir)
    template = args.template or DEFAULT_TEMPLATES[args.split]

    clip_model = clip_tokenizer = None
    if args.clip:
        try:
            clip_model, clip_tokenizer = init_clip(device)
            print("[setup] CLIP ViT-B/32 loaded")
        except Exception as error:  # noqa: BLE001 - optional dependency
            print(f"[skip] CLIP metrics disabled: {error}")

    csd_model = None
    csd_checkpoint = args.csd_weights
    if args.csd_repo and not csd_checkpoint:
        csd_checkpoint = str(Path(args.csd_repo) / "models" / "checkpoint.pth")
    if csd_checkpoint:
        try:
            if args.csd_repo:
                from hyperion.metrics.csd import load_csd_from_repo

                csd_model = load_csd_from_repo(
                    args.csd_repo, csd_checkpoint, device=device
                )
            else:
                from hyperion.metrics.csd import load_csd_model

                csd_model = load_csd_model(csd_checkpoint, device=device)
            print("[setup] CSD model loaded")
        except Exception as error:  # noqa: BLE001 - optional dependency
            print(f"[skip] CSD metrics disabled: {error}")

    lpips_model = None
    if args.lpips:
        try:
            lpips_model = init_lpips(device)
            print("[setup] LPIPS (alex) loaded")
        except Exception as error:  # noqa: BLE001 - optional dependency
            print(f"[skip] LPIPS disabled: {error}")

    dino_model = None
    if args.dino:
        try:
            dino_model = init_dino(device)
            print("[setup] DINOv2 ViT-B/14 loaded")
        except Exception as error:  # noqa: BLE001 - optional dependency
            print(f"[skip] DINO metrics disabled: {error}")

    gram_model = None
    if args.gram:
        try:
            gram_model = init_gram(device)
            print("[setup] VGG-19 features loaded")
        except Exception as error:  # noqa: BLE001 - optional dependency
            print(f"[skip] Gram distance disabled: {error}")

    fields = BASE_FIELDS + OPTIONAL_FIELDS
    rows: List[Dict[str, object]] = []
    missing: List[str] = []

    print(f"\n=== Hyperion benchmark: {args.split} ===")
    print(f"style dir   : {style_dir}")
    print(f"content dir : {content_dir if args.split == 'i2i' else '(not used)'}")
    print(f"pred dir    : {pred_dir}")
    print(f"pairs       : {len(styles) * len(contents)}\n")

    for sty_id in styles:
        style_path = style_dir / f"{sty_id}.png"
        if not style_path.exists():
            print(f"[warn] missing style image: {style_path}")
            continue
        for cnt_id in contents:
            content_path = content_dir / f"{cnt_id}.png" if cnt_id else None
            output_path = pred_dir / template.format(cnt=cnt_id, sty=sty_id)
            row: Dict[str, object] = {
                "cnt_id": cnt_id,
                "sty_id": sty_id,
                "output": str(output_path),
                "status": "ok",
            }
            if not output_path.exists():
                row["status"] = "missing"
                missing.append(str(output_path))
                rows.append(row)
                print(f"[missing] {output_path}")
                continue
            if content_path is not None and not content_path.exists():
                print(f"[warn] missing content image: {content_path}")
                continue

            stm = compute_style_texture_match(str(output_path), str(style_path))
            texture = compute_texture_energy(str(output_path))
            coherence = compute_orientation_coherence(str(output_path))
            row.update({
                "STM": round(stm, 4),
                "Texture_Energy": round(texture, 4),
                "Orientation_Coherence": round(coherence, 4),
            })

            if clip_model is not None:
                try:
                    from hyperion.metrics.clip_eval import compute_clip_i, compute_clip_t

                    row["CLIP-T"] = round(
                        compute_clip_t(clip_model, clip_tokenizer, str(output_path),
                                       args.prompt, device=device), 4
                    )
                    if content_path is not None:
                        row["CLIP-I"] = round(
                            compute_clip_i(clip_model, str(output_path),
                                           str(content_path), device=device), 4
                        )
                except Exception as error:  # noqa: BLE001 - keep other metrics
                    print(f"[warn] CLIP failed for {output_path.name}: {error}")

            if csd_model is not None:
                try:
                    from hyperion.metrics.csd import compute_csd_similarity

                    csd = compute_csd_similarity(
                        csd_model, str(output_path), str(style_path), device=device
                    )
                    row["CSD"] = round(csd, 4)
                    if isinstance(row.get("CLIP-I"), float):
                        row["SCH"] = round(compute_style_content_harmonic(csd, row["CLIP-I"]), 4)
                except Exception as error:  # noqa: BLE001 - keep other metrics
                    print(f"[warn] CSD failed for {output_path.name}: {error}")

            if lpips_model is not None and content_path is not None:
                try:
                    with torch.no_grad():
                        distance = lpips_model(
                            _tensor_for_lpips(output_path, device),
                            _tensor_for_lpips(content_path, device),
                        )
                    row["LPIPS"] = round(float(distance.item()), 4)
                except Exception as error:  # noqa: BLE001 - keep other metrics
                    print(f"[warn] LPIPS failed for {output_path.name}: {error}")

            if dino_model is not None:
                try:
                    from hyperion.metrics.layout_leakage import (
                        compute_layout_leakage_from_patches,
                        extract_dinov2_features,
                    )
                    from hyperion.metrics.perceptual import compute_dino_style_similarity

                    cls_out, patches_out = extract_dinov2_features(
                        dino_model, _tensor_for_dino(output_path, device)
                    )
                    cls_sty, patches_sty = extract_dinov2_features(
                        dino_model, _tensor_for_dino(style_path, device)
                    )
                    row["DINO_Style"] = round(
                        compute_dino_style_similarity(cls_out, cls_sty), 4
                    )
                    row["DINO_Layout_Leakage"] = round(
                        compute_layout_leakage_from_patches(patches_out, patches_sty), 4
                    )
                except Exception as error:  # noqa: BLE001 - keep other metrics
                    print(f"[warn] DINO failed for {output_path.name}: {error}")

            if gram_model is not None:
                try:
                    from hyperion.metrics.perceptual import (
                        compute_gram_distance,
                        extract_vgg_gram_matrices,
                    )

                    grams_out = extract_vgg_gram_matrices(
                        gram_model, _tensor_for_gram(output_path, device)
                    )
                    grams_sty = extract_vgg_gram_matrices(
                        gram_model, _tensor_for_gram(style_path, device)
                    )
                    row["Gram_Distance"] = round(
                        compute_gram_distance(grams_out, grams_sty), 4
                    )
                except Exception as error:  # noqa: BLE001 - keep other metrics
                    print(f"[warn] Gram failed for {output_path.name}: {error}")

            rows.append(row)
            print(f"[ok] cnt={cnt_id or '-'} sty={sty_id} "
                  f"STM={row.get('STM')} Tex={row.get('Texture_Energy')} "
                  f"Orient={row.get('Orientation_Coherence')}")

    ok_rows = [row for row in rows if row.get("status") == "ok"]

    print(f"\n=== Summary ({len(ok_rows)}/{len(rows)} pairs) ===")
    for field in OPTIONAL_FIELDS + BASE_FIELDS[4:]:
        values = [row[field] for row in ok_rows if isinstance(row.get(field), (int, float))]
        if values:
            print(f"  {field:<24}: {np.mean(values):.4f} (n={len(values)})")
    if missing:
        print(f"  missing outputs          : {len(missing)}")

    csv_path = Path(args.save_csv) if args.save_csv else (
        REPO_ROOT / "results" / f"benchmark_{args.split}.csv"
    )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})
    print(f"\nSaved CSV: {csv_path}")

    if args.save_json:
        summary = {
            "split": args.split,
            "num_pairs": len(rows),
            "num_ok": len(ok_rows),
            "num_missing": len(missing),
            "means": {
                field: float(np.mean([
                    row[field] for row in ok_rows
                    if isinstance(row.get(field), (int, float))
                ]))
                for field in OPTIONAL_FIELDS + BASE_FIELDS[4:]
                if any(isinstance(row.get(field), (int, float)) for row in ok_rows)
            },
        }
        json_path = Path(args.save_json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            __import__("json").dumps(summary, indent=2), encoding="utf-8"
        )
        print(f"Saved JSON: {json_path}")

    if args.strict and missing:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
