"""Compare sequential representations while keeping arrival order Fig1->2->3.

Run: python compare_sequential_binning.py
The main experiment remains unchanged. Candidate selection uses Fig1--Fig3
leave-one-image-out validation; Fig4 is only evaluated after selection freezes.
"""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from annotate import ROOT
from bayes import DirichletNaiveBayes, quantile_edges
from experiments import load_frames, metrics, save_images, tint, write_comparison, write_csv, write_json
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "binning_comparison")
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
        stages, final = [], []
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
            save_images(args.output / name, test, test.grid.expand(probability >= .5), probability)
            final.append(row)
            if strategy == "first_image":
                baseline = ROOT / "results/dirichlet_m3/water_probability.npy"
                if baseline.is_file():
                    assert np.array_equal(probability.reshape(test.grid.shape), np.load(baseline))
        write_csv(args.output / "stages.csv", stages)
        write_csv(args.output / "final_comparison.csv", final)
        overlay = test.image.copy()
        tint(overlay, test.truth, (0, 200, 255))
        write_png(args.output / "fig4_ground_truth_overlay.png", overlay)
        write_comparison(args.output, "comparison.png", final)
    print(f"Results: {args.output.resolve()}")


if __name__ == "__main__":
    main()
