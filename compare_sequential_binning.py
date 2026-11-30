"""Compare sequential representations while keeping arrival order Fig1->2->3.

Run: python compare_sequential_binning.py
The main experiment remains unchanged. Candidate selection uses Fig1--Fig3
leave-one-image-out validation; Fig4 is only evaluated after selection freezes.
For each final binning model, also compare minimum-error decisions, two
minimum-risk settings, and the raw prediction with the common morphology.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_closing, binary_opening
from threadpoolctl import threadpool_limits

from annotate import ROOT
from bayes import DirichletNaiveBayes, minimum_risk_threshold, quantile_edges
from experiments import (
    Q2_RESULTS, load_frames, metrics, save_images, tint, write_comparison, write_csv, write_json,
)
from features import write_png


def fixed_edges():
    """Predeclared value thresholds, independent of all image data and labels."""
    return (
        np.linspace(0, 100, 9)[1:-1],
        np.array([-12, -6, -3, 0, 3, 6, 12]),
        np.array([-12, -6, -3, 0, 3, 6, 12]),
        np.array([.25, .5, 1, 2, 4, 8, 16]),
        np.array([.25, .5, 1, 2, 4, 8, 16]),
    )


class SequentialModel:
    def __init__(self, strategy, bins=8):
        self.strategy = strategy
        self.bins = bins
        self.history = []
        self.model = None

    def update(self, x, y):
        if self.strategy == "prefix_rebin":
            self.history.append((x.copy(), y.copy()))
            all_x = np.concatenate([v[0] for v in self.history])
            all_y = np.concatenate([v[1] for v in self.history])
            # Old counts cannot be reused when edges change. Replay all arrived
            # samples and add the Dirichlet pseudocounts exactly once.
            self.model = DirichletNaiveBayes(quantile_edges(all_x, self.bins)).update(all_x, all_y)
        elif self.strategy in ("first_image", "fixed_physical"):
            if self.model is None:
                edges = fixed_edges() if self.strategy == "fixed_physical" else quantile_edges(x, self.bins)
                self.model = DirichletNaiveBayes(edges)
            self.model.update(x, y)
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")
        return self

    def predict_water(self, x):
        return self.model.predict_water(x)


def fit_sequence(config, frames):
    model = SequentialModel(*config)
    for frame in frames:
        model.update(*frame.samples())
    return model


def validation(train, output):
    configs = [(strategy, bins) for bins in (4, 6, 8, 12, 16)
               for strategy in ("first_image", "prefix_rebin")]
    configs += [("fixed_physical", 8)]
    folds, summary = [], []
    for strategy, bins in configs:
        current = []
        for held in train:
            model = fit_sequence((strategy, bins), [f for f in train if f is not held])
            probability = model.predict_water(held.features)
            if not np.isfinite(probability).all():
                raise ValueError(f"Non-finite validation probabilities: {strategy}/{held.name}")
            row = {"strategy": strategy, "feature_bins": bins,
                   "held_out": held.name, **metrics(held.grid.expand(probability >= .5), held.truth)}
            folds.append(row)
            current.append(row)
        summary.append({
            "strategy": strategy, "feature_bins": current[0]["feature_bins"],
            **{f"{r['held_out']}_iou": r["iou"] for r in current},
            "mean_iou": float(np.mean([r["iou"] for r in current])),
        })
    write_csv(output / "validation_folds.csv", folds)
    write_csv(output / "validation_summary.csv", summary)
    selected = max(summary, key=lambda row: row["mean_iou"])
    # Written before any Fig4 model evaluation.
    write_json(output / "selection.json", {
        "selection_images": [f.name for f in train], "selection_metric": "Mean held-out-image water IoU",
        "selected": selected, "arrival_order": [f.name for f in train],
        "threshold": .5, "image_block_size": 8,
        "feature_bin_counts_are_not_image_grid_sizes": True,
        "prefix_rebin": "Use arrived samples only; retain features and rebuild every previous histogram when edges change",
        "fixed_edges": [v.tolist() for v in fixed_edges()],
        "limitations": "Fig4 has been examined in earlier exploratory experiments; three validation images do not guarantee generalization",
    })
    return selected


def risk_validation(train, configs, output):
    """Tune each final model using training-image folds, never Fig4.

    Match experiments.py: C_FP=1, identical C_FN candidates and IoU objective.
    Each fold rebuilds the representation using only its training images, in
    their original arrival order. Cost ratios are tuning parameters here.
    """
    costs = (.25, .5, 1., 2., 3., 4.)
    folds, summary = [], []
    for strategy, bins in configs:
        name = f"{strategy}_{bins}"
        current = []
        for held in train:
            model = fit_sequence((strategy, bins), [f for f in train if f is not held])
            probability = model.predict_water(held.features)
            if not np.isfinite(probability).all():
                raise ValueError(f"Non-finite risk validation probabilities: {name}/{held.name}")
            for cost in costs:
                threshold = minimum_risk_threshold(1, cost)
                row = {
                    "model": name, "held_out": held.name,
                    "false_positive_cost": 1., "false_negative_cost": cost,
                    "decision_threshold": threshold,
                    **metrics(held.grid.expand(probability >= threshold), held.truth),
                }
                folds.append(row)
                current.append(row)
        for cost in costs:
            subset = [r for r in current if r["false_negative_cost"] == cost]
            summary.append({
                "model": name, "false_positive_cost": 1., "false_negative_cost": cost,
                "decision_threshold": minimum_risk_threshold(1, cost),
                **{f"{r['held_out']}_iou": r["iou"] for r in subset},
                "mean_iou": float(np.mean([r["iou"] for r in subset])),
                "mean_precision": float(np.mean([r["precision"] for r in subset])),
                "mean_recall": float(np.mean([r["recall"] for r in subset])),
            })
    write_csv(output / "risk_validation_folds.csv", folds)
    write_csv(output / "risk_validation.csv", summary)
    selected = {
        f"{strategy}_{bins}": max(
            (r for r in summary if r["model"] == f"{strategy}_{bins}"),
            key=lambda r: (r["mean_iou"], -abs(np.log(r["false_negative_cost"]))),
        )
        for strategy, bins in configs
    }
    # Freeze choices before evaluating any model on Fig4.
    write_json(output / "risk_selection.json", {
        "selection_images": [f.name for f in train],
        "selection_metric": "Mean held-out-image water IoU; ties favor cost ratio closest to 1",
        "candidate_false_negative_costs": list(costs),
        "fixed_comparison_costs": {"false_positive": 1, "false_negative": 2},
        "selected": selected,
        "scope": "Only final classifiers after all three images; original sequential stages remain at threshold 0.5",
        "interpretation": "Cost ratios selected for IoU are hyperparameters, not measured application costs",
        "postprocessing": "Raw threshold-0.5 blocks only; 3x3 opening then closing, edge padding of 2 blocks",
    })
    return selected


def aligned_runs(output, name, test, probability, n_train, selected):
    """Reuse one posterior for all decisions; filter only the raw prediction."""
    raw = test.grid.expand(probability >= .5)
    padded = np.pad(raw[::test.grid.size, ::test.grid.size], 2, mode="edge")
    kernel = np.ones((3, 3), dtype=bool)
    filtered = test.grid.expand(
        binary_closing(binary_opening(padded, structure=kernel), structure=kernel)[2:-2, 2:-2]
    )
    rows = []
    for decision, cost in (("min_error", 1.), ("risk_fn2", 2.),
                           ("risk_cv", selected["false_negative_cost"]), ("morphology", 1.)):
        threshold = minimum_risk_threshold(1, cost)
        prediction = filtered if decision == "morphology" else test.grid.expand(probability >= threshold)
        folder = name if decision == "min_error" else f"{name}_{decision}"
        if decision != "min_error":
            save_images(output / name / decision, test, prediction,
                        None if decision == "morphology" else probability)
        scores = metrics(prediction, test.truth)
        rows.append({
            "model": folder, "binning_model": name, "decision": decision,
            "decision_threshold": threshold, "false_positive_cost": 1., "false_negative_cost": cost,
            "postprocessing": "open_then_close_3x3_blocks" if decision == "morphology" else "none",
            "validation_iou": selected["mean_iou"] if decision == "risk_cv" else None,
            "train_blocks": n_train, "image_block_size": test.grid.size,
            **scores, "mean_loss_fp1_fn2": (scores["fp"] + 2 * scores["fn"]) / test.truth.size,
        })
    return rows


def write_aligned_comparison(output, rows):
    """One row per binning method, with the same four decisions in each row."""
    side, header = 280, 44
    names = list(dict.fromkeys(r["binning_model"] for r in rows))
    panel = Image.new("RGB", (side * 5, (side + header) * len(names)), "white")
    draw = ImageDraw.Draw(panel)
    for index, name in enumerate(names):
        top = index * (side + header)
        items = [("fig4_ground_truth_overlay.png", name, "Fig4 manual mask")]
        items += [(Path(name) / r["decision"] / "overlay.png", r["decision"],
                   f"IoU {r['iou']:.3f} | threshold {r['decision_threshold']:.3f}")
                  for r in rows if r["binning_model"] == name]
        for column, (path, title, detail) in enumerate(items):
            left = column * side
            draw.text((left + 6, top + 4), title, fill="black")
            draw.text((left + 6, top + 21), detail, fill="black")
            with Image.open(output / path) as source:
                panel.paste(source.resize((side, side), Image.Resampling.LANCZOS), (left, top + header))
    panel.save(output / "aligned_comparison.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / Q2_RESULTS / "binning_comparison")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        frames = load_frames(ROOT / "picture", ROOT / "masks")
        train, test = frames[:3], frames[3]
        selected = validation(train, args.output)
        selected_config = (selected["strategy"], selected["feature_bins"])
        # Compare the three representations, plus a different bin count only
        # if training-image validation selects it.
        configs = list(dict.fromkeys([
            ("first_image", 8), ("fixed_physical", 8), ("prefix_rebin", 8), selected_config,
        ]))
        selected_risks = risk_validation(train, configs, args.output)
        stages, final, aligned = [], [], []
        for strategy, bins in configs:
            model = SequentialModel(strategy, bins)
            name = f"{strategy}_{bins}"
            n_train = 0
            for stage, frame in enumerate(train, 1):
                x, y = frame.samples()
                n_train += len(y)
                model.update(x, y)
                probability = model.predict_water(test.features)
                assert np.isfinite(probability).all()
                row = {"model": name, "stage": stage, "new_image": frame.name,
                       "train_blocks": n_train, **metrics(test.grid.expand(probability >= .5), test.truth)}
                stages.append(row)
                print(f"{name} stage {stage}: IoU={row['iou']:.4f}", flush=True)
            save_images(args.output / name / "min_error", test,
                        test.grid.expand(probability >= .5), probability)
            final.append(row)
            aligned.extend(aligned_runs(args.output, name, test, probability, n_train, selected_risks[name]))
            if (strategy, bins) == ("first_image", 8):
                baseline = args.output.parent / "sequential_stages" / "dirichlet_m3" / "water_probability.npy"
                if baseline.is_file():
                    assert np.array_equal(probability.reshape(test.grid.shape), np.load(baseline))
        write_csv(args.output / "stages.csv", stages)
        write_csv(args.output / "final_comparison.csv", final)
        write_csv(args.output / "aligned_comparison.csv", aligned)
        overlay = test.image.copy()
        tint(overlay, test.truth, (0, 200, 255))
        write_png(args.output / "fig4_ground_truth_overlay.png", overlay)
        overlays = {row["model"]: args.output / row["model"] / "min_error" for row in final}
        write_comparison(args.output, "comparison.png", final, overlays)
        write_aligned_comparison(args.output, aligned)
    print(f"Results: {args.output.resolve()}")


if __name__ == "__main__":
    main()
