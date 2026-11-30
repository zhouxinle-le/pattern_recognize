"""Compare 5D and 9D features for the first-image Dirichlet model in question 2."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from skimage.color import rgb2lab
from threadpoolctl import threadpool_limits

from annotate import ROOT
from compare_sequential_binning import fit_sequence
from experiments import (
    Q2_RESULTS, apply_block_morphology, load_frames, metrics, save_images, tint,
    write_comparison_grid, write_csv,
)
from features import write_png


def extend_texture(frame):
    """Append chroma spread, robust lightness range and gradient anisotropy."""
    lab = rgb2lab(frame.image.astype(np.float32) / 255.0)
    blocks = frame.grid.blocks(lab)
    lightness = blocks[..., 0]
    chroma_sd = np.nanstd(blocks[..., 1:], axis=(2, 3))
    low, high = np.nanpercentile(lightness, (10, 90), axis=(2, 3))

    gradient_means = []
    gradient_counts = []
    for axis in (3, 2):
        differences = np.abs(np.diff(lightness, axis=axis))
        total = np.nansum(differences, axis=(2, 3))
        count = np.isfinite(differences).sum(axis=(2, 3))
        gradient_means.append(np.divide(total, count, out=np.zeros_like(total), where=count > 0))
        gradient_counts.append(count)
    horizontal, vertical = gradient_means
    # A partial border block needs both directions to measure anisotropy.
    has_both_directions = (gradient_counts[0] > 0) & (gradient_counts[1] > 0)
    imbalance = np.where(has_both_directions, np.abs(horizontal - vertical), 0)
    features = np.column_stack((frame.features, chroma_sd.reshape(-1, 2),
                                (high - low).ravel(), imbalance.ravel()))
    return replace(frame, features=features)


def predictions(train, frame):
    model = fit_sequence(("first_image", 8), train)
    probability = model.predict_water(frame.features)
    if not np.isfinite(probability).all():
        raise ValueError(f"{frame.name}: non-finite water probability")
    raw = frame.grid.expand(probability >= .5)
    return probability, {"raw": raw, "morphology": apply_block_morphology(frame.grid, raw)}


def run(frames, output):
    output.mkdir(parents=True, exist_ok=True)
    variants = {"original_5": frames, "texture_9": [extend_texture(frame) for frame in frames]}
    folds, summary, results = [], [], []
    for name, variant in variants.items():
        train, test = variant[:3], variant[3]
        fold_scores = {"raw": {}, "morphology": {}}
        for held_out in train:
            fold_train = [frame for frame in train if frame is not held_out]
            _, masks = predictions(fold_train, held_out)
            for mode, mask in masks.items():
                scores = metrics(mask, held_out.truth)
                folds.append({"features": name, "mode": mode, "image": held_out.name, **scores})
                fold_scores[mode][held_out.name] = scores["iou"]
        for mode, scores in fold_scores.items():
            summary.append({"features": name, "mode": mode, **scores,
                            "mean_iou": float(np.mean(list(scores.values())))})

        probability, masks = predictions(train, test)
        for mode, mask in masks.items():
            folder = output / name / mode
            save_images(folder, test, mask, probability if mode == "raw" else None)
            results.append({"features": name, "mode": mode, "image": test.name,
                            **metrics(mask, test.truth)})

    write_csv(output / "validation_folds.csv", folds)
    write_csv(output / "validation_summary.csv", summary)
    write_csv(output / "fig4_metrics.csv", results)

    test = frames[3]
    truth = test.image.copy()
    tint(truth, test.truth, (0, 200, 255))
    truth_path = output / "fig4_ground_truth_overlay.png"
    write_png(truth_path, truth)
    panels = [(truth_path, "Fig4 manual mask", "")]
    for mode in ("raw", "morphology"):
        for row in results:
            if row["mode"] == mode:
                name = row["features"]
                title = "5D original" if name == "original_5" else "9D texture"
                caption = f"IoU {row['iou']:.2%}  |  Recall {row['recall']:.2%}"
                panels.append((output / name / mode / "overlay.png", f"{title} ({mode})", caption))
    write_comparison_grid(output / "comparison.png", [panels], side=320)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=ROOT / "picture")
    parser.add_argument("--masks", type=Path, default=ROOT / "masks")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / Q2_RESULTS / "texture_comparison")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(load_frames(args.images, args.masks), args.output)
    print(f"Results: {args.output.resolve()}")


if __name__ == "__main__":
    main()
