import argparse
import csv
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
from string import ascii_lowercase
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_closing, binary_opening
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from threadpoolctl import threadpool_limits

from annotate import FIGURES, ROOT
from bayes import DirichletNaiveBayes, GaussianBayes, minimum_risk_threshold, quantile_edges
from features import BlockGrid, extract_features, read_image, training_labels, write_png


Q1_RESULTS = "01_gaussian_bayes"
Q2_RESULTS = "02_sequential_dirichlet_bayes"
Q3_RESULTS = "03_svm_linear_rbf"

REGIONS = {
    "bridge_and_shadow": (320, 105, 635, 260),
    "lower_left_mudflat": (25, 380, 490, 940),
    "narrow_left_channel": (0, 185, 380, 350),
    "vegetated_riverbank": (425, 345, 745, 950),
}


@dataclass
class Frame:
    name: str
    image: np.ndarray
    truth: np.ndarray
    grid: BlockGrid
    features: np.ndarray
    extraction_seconds: float

    def __post_init__(self):
        self.fractions = self.grid.water_fractions(self.truth)
        self.labels = training_labels(self.fractions)

    def samples(self):
        valid = self.labels >= 0
        return self.features[valid], self.labels[valid]


def load_frames(image_dir, mask_dir):
    frames = []
    for name in FIGURES:
        image = read_image(image_dir / f"{name}.jpg")
        mask = read_image(mask_dir / f"{name}_mask.png", "L")
        if mask.shape != image.shape[:2] or not np.isin(mask, (0, 255)).all():
            raise ValueError(f"{name}: expected a same-size binary 0/255 mask")
        grid = BlockGrid(*mask.shape)
        start = perf_counter()
        features = extract_features(image, grid)
        frames.append(Frame(name, image, mask != 0, grid, features, perf_counter() - start))
    return frames


def training_set(frames):
    features, labels = zip(*(frame.samples() for frame in frames))
    return np.concatenate(features), np.concatenate(labels)


def ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def metrics(prediction, truth):
    tp = int(np.count_nonzero(prediction & truth))
    fp = int(np.count_nonzero(prediction & ~truth))
    fn = int(np.count_nonzero(~prediction & truth))
    tn = int(truth.size - tp - fp - fn)
    return {
        "iou": ratio(tp, tp + fp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "accuracy": ratio(tp + tn, truth.size),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def apply_block_morphology(grid, prediction):
    """Open and then close a binary prediction with a 3×3 block kernel."""
    blocks = prediction[::grid.size, ::grid.size]
    # Edge padding keeps the operation from erasing water at frame edges.
    padded = np.pad(blocks, 2, mode="edge")
    kernel = np.ones((3, 3), dtype=bool)
    closed = binary_closing(binary_opening(padded, structure=kernel), structure=kernel)
    return grid.expand(closed[2:-2, 2:-2])


def tint(image, selected, color):
    image[selected] = (0.58 * image[selected] + 0.42 * np.asarray(color)).astype(np.uint8)


def save_images(folder, test, prediction, probability):
    write_png(folder / "mask.png", prediction.astype(np.uint8) * 255)
    overlay = test.image.copy()
    tint(overlay, prediction, (0, 200, 255))
    write_png(folder / "overlay.png", overlay)
    errors = test.image.copy()
    tint(errors, prediction & ~test.truth, (255, 0, 0))
    tint(errors, ~prediction & test.truth, (25, 120, 255))
    write_png(folder / "errors.png", errors)
    if probability is not None:
        np.save(folder / "water_probability.npy", probability.reshape(test.grid.shape))
        palette = np.array([[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]])
        levels = np.linspace(0, 1, len(palette))
        probabilities = test.grid.expand(probability)
        heatmap = np.stack([np.interp(probabilities, levels, channel) for channel in palette.T], axis=-1)
        write_png(folder / "water_probability.png", np.rint(heatmap).astype(np.uint8))


def evaluate(folder, name, test, predict, fit_seconds, n_train, probabilistic, threshold=None):
    start = perf_counter()
    scores = predict()
    elapsed = perf_counter() - start
    if not np.isfinite(scores).all():
        raise ValueError(f"{name} produced non-finite scores")
    if threshold is None:
        threshold = 0.5 if probabilistic else 0
    prediction = test.grid.expand(scores >= threshold)
    save_images(folder, test, prediction, scores if probabilistic else None)
    row = {
        "model": name, "block_size": test.grid.size, "train_blocks": n_train,
        "fit_seconds": fit_seconds, "inference_seconds": elapsed,
        **metrics(prediction, test.truth),
    }
    print(f"{name}: water IoU={row['iou']:.4f}", flush=True)
    return row, prediction


def fit_bayes_predictor(family, train_frames):
    """Fit using training images only; return a function of unlabelled features."""
    start = perf_counter()
    x, y = training_set(train_frames)
    if family == "gaussian":
        scaler = StandardScaler().fit(x)
        model = GaussianBayes().fit(scaler.transform(x), y)

        def predict(features):
            return model.predict_water(scaler.transform(features))
    elif family == "dirichlet_m3":
        first_x, _ = train_frames[0].samples()
        model = DirichletNaiveBayes(quantile_edges(first_x))
        for frame in train_frames:
            model.update(*frame.samples())
        predict = model.predict_water
    else:
        raise ValueError(f"Unknown Bayes family: {family}")
    return predict, perf_counter() - start, len(y)


def tune_bayes_risks(train_frames, output):
    """Choose cost ratios by mean pixel IoU on three held-out training images.

    C_FP is fixed to 1. C_FN is a tuning parameter, not an estimated real-world
    economic cost. Fig4 is never passed to this function. Standardization and
    quantile edges are refitted inside each fold to prevent validation leakage.
    """
    false_negative_costs = (0.25, 0.5, 1.0, 2.0, 3.0, 4.0)
    families = ("gaussian", "dirichlet_m3")
    rows = []
    for held_out in train_frames:
        training = [frame for frame in train_frames if frame is not held_out]
        print(f"Bayes risk validation: holding out {held_out.name}", flush=True)
        for family in families:
            predict, _, _ = fit_bayes_predictor(family, training)
            probabilities = predict(held_out.features)
            if not np.isfinite(probabilities).all():
                raise ValueError("Non-finite validation probabilities")
            for cost in false_negative_costs:
                threshold = minimum_risk_threshold(1, cost)
                prediction = held_out.grid.expand(probabilities >= threshold)
                rows.append({
                    "family": family, "held_out": held_out.name,
                    "false_positive_cost": 1.0, "false_negative_cost": cost,
                    "decision_threshold": threshold, **metrics(prediction, held_out.truth),
                })
    write_csv(output / "risk_validation_folds.csv", rows)
    summary = []
    for family in families:
        for cost in false_negative_costs:
            subset = [r for r in rows if r["family"] == family and r["false_negative_cost"] == cost]
            summary.append({
                "family": family, "false_positive_cost": 1.0,
                "false_negative_cost": cost, "decision_threshold": minimum_risk_threshold(1, cost),
                **{f"{r['held_out']}_iou": r["iou"] for r in subset},
                "mean_iou": float(np.mean([r["iou"] for r in subset])),
                "mean_precision": float(np.mean([r["precision"] for r in subset])),
                "mean_recall": float(np.mean([r["recall"] for r in subset])),
            })
    write_csv(output / "risk_validation.csv", summary)
    selected = {
        family: max(
            (r for r in summary if r["family"] == family),
            key=lambda r: (r["mean_iou"], -abs(np.log(r["false_negative_cost"]))),
        )
        for family in families
    }
    # Save and freeze choices before any final test-image evaluation.
    write_json(output / "risk_selection.json", {
        "selection_images": [frame.name for frame in train_frames],
        "selection_metric": "Mean held-out-image water IoU; ties favor cost ratio closest to 1",
        "candidate_false_negative_costs": list(false_negative_costs),
        "fixed_comparison_costs": {"false_positive": 1, "false_negative": 2},
        "selected": selected,
        "scope": "Only final classifiers after all three images; original sequential stages remain at threshold 0.5",
        "interpretation": "Cost ratios selected for IoU are hyperparameters, not measured application costs",
    })
    return selected


def risk_runs(output, folders, train_frames, test):
    selected = tune_bayes_risks(train_frames, output)
    rows = []
    test_features = test.features
    for family, config in selected.items():
        predict, fit_seconds, n_train = fit_bayes_predictor(family, train_frames)
        # Reuse exactly the same posterior for all three decisions.
        probabilities = predict(test_features)
        decisions = (
            ("min_error", 1.0),
            ("risk_fn2", 2.0),
            ("risk_cv", config["false_negative_cost"]),
        )
        for decision, cost in decisions:
            threshold = minimum_risk_threshold(1, cost)
            name = f"{family}_{decision}"
            folder = folders[family] / decision
            row, _ = evaluate(
                folder, name, test, lambda: probabilities,
                fit_seconds, n_train, True, threshold=threshold,
            )
            # evaluate receives cached probabilities; its duration is not a model
            # inference benchmark. All decisions share the same fitted model.
            row["inference_seconds"] = None
            rows.append({
                **row, "family": family, "decision": decision,
                "decision_threshold": threshold, "false_positive_cost": 1.0,
                "false_negative_cost": cost,
                "validation_iou": config["mean_iou"] if decision == "risk_cv" else None,
                # One common cost function permits comparison across all rows.
                "mean_loss_fp1_fn2": (row["fp"] + 2 * row["fn"]) / test.truth.size,
            })
    for family, folder in folders.items():
        write_csv(folder / "risk_comparison.csv", [row for row in rows if row["family"] == family])
    return rows


def gaussian_run(folder, name, train_frames, test):
    x, y = training_set(train_frames)
    start = perf_counter()
    scaler = StandardScaler().fit(x)
    model = GaussianBayes().fit(scaler.transform(x), y)
    fit_seconds = perf_counter() - start
    return evaluate(
        folder, name, test, lambda: model.predict_water(scaler.transform(test.features)),
        fit_seconds, len(y), True,
    )


def sequential_runs(output, train_frames, test):
    first_x, _ = train_frames[0].samples()
    start = perf_counter()
    edges = quantile_edges(first_x)
    increment = DirichletNaiveBayes(edges)
    init_seconds = perf_counter() - start
    rows = []
    test_x = test.features
    for stage, frame in enumerate(train_frames, 1):
        x, y = frame.samples()
        start = perf_counter()
        increment.update(x, y)
        fit_seconds = perf_counter() - start
        if stage == 1:
            fit_seconds += init_seconds
        name = f"dirichlet_m{stage}"
        row, prediction = evaluate(
            output / name, name, test, lambda: increment.predict_water(test_x),
            fit_seconds, int(increment.class_alpha.sum() - 2), True,
        )
        rows.append({**row, "new_image": frame.name, "new_blocks": len(y)})
        write_json(output / name / "state.json", increment.state())
    all_x, all_y = training_set(train_frames)
    batch = DirichletNaiveBayes(edges).update(all_x, all_y)
    identical_counts = batch.state() == increment.state()
    difference = float(np.max(np.abs(batch.predict_water(test_x) - increment.predict_water(test_x))))
    if not identical_counts or difference > 1e-12:
        raise RuntimeError("Sequential and batch Dirichlet updates disagree")
    write_json(output / "batch_check.json", {
        "identical_counts": identical_counts, "max_probability_difference": difference,
    })
    return rows, row, prediction


def make_svm(kernel, c, gamma):
    if kernel == "linear":
        return LinearSVC(C=c, dual=False, random_state=0, max_iter=10000)
    return SVC(C=c, gamma=gamma, kernel="rbf", cache_size=256)


def tune_svms(train_frames, output):
    c_values = (0.1, 1, 10)
    gamma_values = (0.1, 1, 10)
    configurations = [("linear", c, None) for c in c_values]
    configurations.extend(("rbf", c, gamma) for c, gamma in product(c_values, gamma_values))
    scores = {config: [] for config in configurations}
    elapsed = {config: [] for config in configurations}
    for held_out in train_frames:
        x, y = training_set([frame for frame in train_frames if frame is not held_out])
        scaler = StandardScaler().fit(x)
        x = scaler.transform(x)
        validation = scaler.transform(held_out.features)
        print(f"SVM validation: holding out {held_out.name}", flush=True)
        for config in configurations:
            start = perf_counter()
            model = make_svm(*config).fit(x, y)
            elapsed[config].append(perf_counter() - start)
            prediction = held_out.grid.expand(model.decision_function(validation) >= 0)
            scores[config].append(metrics(prediction, held_out.truth)["iou"])
    rows = []
    for kernel, c, gamma in configurations:
        config = (kernel, c, gamma)
        rows.append({
            "kernel": kernel, "C": c, "gamma": gamma,
            **{f"{frame.name}_iou": score for frame, score in zip(train_frames, scores[config])},
            "mean_iou": float(np.mean(scores[config])),
            "total_fit_seconds": sum(elapsed[config]),
        })
    write_csv(output / "svm_validation.csv", rows)
    return [
        max((row for row in rows if row["kernel"] == kernel), key=lambda row: row["mean_iou"])
        for kernel in ("linear", "rbf")
    ]


def svm_runs(output, train_frames, test):
    x, y = training_set(train_frames)
    rows = []
    predictions = {}
    for config in tune_svms(train_frames, output):
        kernel = config["kernel"]
        start = perf_counter()
        scaler = StandardScaler().fit(x)
        model = make_svm(kernel, config["C"], config["gamma"]).fit(scaler.transform(x), y)
        seconds = perf_counter() - start
        name = f"svm_{kernel}"
        row, predictions[name] = evaluate(
            output / kernel / "raw", name, test,
            lambda: model.decision_function(scaler.transform(test.features)),
            seconds, len(y), False,
        )
        rows.append({**row, "C": config["C"], "gamma": config["gamma"], "validation_iou": config["mean_iou"]})
    return rows, predictions


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def write_comparison_grid(path, rows, side):
    """Render a grid with lettered, bold titles in row-major order."""
    header = 52
    columns = max(len(row) for row in rows)
    panel = Image.new("RGB", (side * columns, (side + header) * len(rows)), "white")
    draw = ImageDraw.Draw(panel)
    try:
        title_font = ImageFont.truetype("DejaVuSans-Bold.ttf", size=18)
        title_stroke = 0
    except OSError:
        title_font = ImageFont.load_default(size=18)
        title_stroke = 1
    detail_font = ImageFont.load_default(size=14)

    labels = iter(ascii_lowercase)
    for row_index, row in enumerate(rows):
        top = row_index * (side + header)
        for column, (source_path, title, detail) in enumerate(row):
            left = column * side
            draw.text((left + 8, top + 7), f"({next(labels)}) {title}", fill="black",
                      font=title_font, stroke_width=title_stroke, stroke_fill="black")
            if detail:
                draw.text((left + 8, top + 31), detail, fill="black", font=detail_font)
            with Image.open(source_path) as source:
                tile = source.resize((side, side), Image.Resampling.LANCZOS)
            panel.paste(tile, (left, top + header))
    panel.save(path)


def write_comparison(output, filename, rows, overlays=None, truth_overlay=None):
    if overlays is None:
        overlays = {row["model"]: output / row["model"] for row in rows}
    if truth_overlay is None:
        truth_overlay = output / "fig4_ground_truth_overlay.png"
    items = [(truth_overlay, "Fig4 manual mask", "")]
    for row in rows:
        title = f"Dirichlet {row['binning_model']}" if row.get("binning_model") else row["model"]
        detail = f"IoU {row['iou']:.3f}"
        if "decision" in row:
            detail += f"  |  {row['decision']}  |  FN cost {float(row['false_negative_cost']):g}"
        items.append((overlays[row["model"]] / "overlay.png", title, detail))
    write_comparison_grid(output / filename, [items], side=320)


def write_gaussian_comparison(output, truth_overlay, risk_rows, morphology_iou):
    decisions = {row["decision"]: row for row in risk_rows}
    panels = [(truth_overlay, "Fig4 manual mask", "")]
    for decision, title in (
        ("min_error", "Minimum error"),
        ("risk_fn2", "Minimum risk (fixed cost)"),
        ("risk_cv", "Minimum risk (CV cost)"),
    ):
        row = decisions[decision]
        overlay = output / "minimum_risk" / decision / "overlay.png"
        detail = f"IoU {row['iou']:.3f}  |  FN cost {row['false_negative_cost']:g}"
        panels.append((overlay, title, detail))
    panels.append((output / "morphology" / "overlay.png", "Morphology",
                   f"IoU {morphology_iou:.3f}  |  3x3 opening then closing"))
    write_comparison_grid(output / "gaussian_comparison.png", [panels], side=320)


def horizontal_binning_metrics(row):
    return {
        "model": row["model"],
        "binning_model": row["binning_model"],
        "block_size": row["image_block_size"],
        **{key: row[key] for key in ("train_blocks", "iou", "f1", "precision", "recall",
                                    "accuracy", "tp", "fp", "fn", "tn")},
    }


def write_horizontal_model_comparison(output, gaussian, svm, representative, binning_output):
    raw = representative["min_error"]
    rows = [gaussian, horizontal_binning_metrics(raw), *svm]
    svm_output = output.parent
    gaussian_output = svm_output.parent / Q1_RESULTS
    overlays = {
        gaussian["model"]: gaussian_output / "raw",
        raw["model"]: binning_output / raw["binning_model"] / raw["decision"],
        "svm_linear": svm_output / "linear" / "raw",
        "svm_rbf": svm_output / "rbf" / "raw",
    }
    write_csv(output / "model_comparison.csv", rows)
    write_comparison(output, "model_comparison.png", rows, overlays)


def write_horizontal_risk_comparison(output, gaussian_rows, representative, binning_output):
    rows = list(gaussian_rows)
    gaussian_risk = output.parent.parent / Q1_RESULTS / "minimum_risk"
    overlays = {row["model"]: gaussian_risk / row["decision"] for row in gaussian_rows}
    for decision in ("min_error", "risk_fn2", "risk_cv"):
        row = representative[decision]
        rows.append({
            **horizontal_binning_metrics(row),
            "family": "dirichlet",
            **{key: row[key] for key in ("decision", "decision_threshold", "false_positive_cost",
                                        "false_negative_cost", "validation_iou", "mean_loss_fp1_fn2")},
        })
        overlays[row["model"]] = binning_output / row["binning_model"] / decision
    write_csv(output / "risk_comparison.csv", rows)
    write_comparison(output, "risk_comparison.png", rows, overlays)


def write_regions(output, test, predictions):
    rows = []
    for name, prediction in predictions.items():
        for region, (x0, y0, x1, y1) in REGIONS.items():
            crop = np.s_[y0:y1, x0:x1]
            rows.append({"model": name, "region": region, "x0": x0, "y0": y0, "x1": x1, "y1": y1,
                         **metrics(prediction[crop], test.truth[crop])})
    write_csv(output / "fig4_regions.csv", rows)


def run(args):
    from compare_sequential_binning import run_binning_comparison, select_horizontal_representative

    gaussian_output = args.output / Q1_RESULTS
    sequential_output = args.output / Q2_RESULTS
    svm_output = args.output / Q3_RESULTS
    stages = sequential_output / "sequential_stages"
    output = svm_output / "cross_question_comparison"
    for folder in (gaussian_output, stages, output):
        folder.mkdir(parents=True, exist_ok=True)
    frames = load_frames(args.images, args.masks)
    train_frames, test = frames[:3], frames[3]
    write_csv(output / "data_summary.csv", [
        {
            "image": frame.name, "role": "test" if frame is test else "train",
            "total_blocks": len(frame.labels), "water_pixels": int(frame.truth.sum()),
            "water_training_blocks": None if frame is test else int(np.sum(frame.labels == 1)),
            "nonwater_training_blocks": None if frame is test else int(np.sum(frame.labels == 0)),
            "ignored_training_blocks": None if frame is test else int(np.sum(frame.labels == -1)),
            "extraction_seconds": frame.extraction_seconds,
        }
        for frame in frames
    ])
    truth_mask = test.truth.astype(np.uint8) * 255
    write_png(output / "fig4_ground_truth.png", truth_mask)
    truth_overlay = test.image.copy()
    tint(truth_overlay, test.truth, (0, 200, 255))
    write_png(output / "fig4_ground_truth_overlay.png", truth_overlay)
    predictions = {}
    gaussian, predictions["gaussian_lab_texture"] = gaussian_run(
        gaussian_output / "raw", "gaussian_lab_texture", train_frames, test
    )
    sequential, _, predictions["dirichlet_m3"] = sequential_runs(stages, train_frames, test)
    write_csv(stages / "sequential_results.csv", sequential)
    write_comparison(stages, "sequential_comparison.png", sequential,
                     truth_overlay=output / "fig4_ground_truth_overlay.png")
    svm, svm_predictions = svm_runs(svm_output, train_frames, test)
    predictions.update(svm_predictions)
    binning_output = sequential_output / "binning_comparison"
    aligned = run_binning_comparison(train_frames, test, binning_output)
    representative = select_horizontal_representative(aligned)
    write_horizontal_model_comparison(output, gaussian, svm, representative, binning_output)
    if test.truth.shape == (1000, 1000):
        write_regions(output, test, predictions)

    if args.risk_comparison:
        risks = risk_runs(output, {
            "gaussian": gaussian_output / "minimum_risk",
            "dirichlet_m3": sequential_output / "minimum_risk",
        }, train_frames, test)
        gaussian_risks = [row for row in risks if row["family"] == "gaussian"]
        write_horizontal_risk_comparison(output, gaussian_risks, representative, binning_output)

    if args.morphology:
        rows = []
        processed_outputs = {
            "gaussian_lab_texture": gaussian_output / "morphology",
            "dirichlet_m3": sequential_output / "morphology",
            "svm_linear": svm_output / "linear" / "morphology",
            "svm_rbf": svm_output / "rbf" / "morphology",
        }
        for name, prediction in predictions.items():
            filtered = apply_block_morphology(test.grid, prediction)
            save_images(processed_outputs[name], test, filtered, None)
            rows.extend({"model": name, "morphology": method, **metrics(mask, test.truth)}
                        for method, mask in (("raw", prediction), ("open_then_close_3x3_blocks", filtered)))
        write_csv(output / "morphology_comparison.csv", rows)
        for folder, names in (
            (gaussian_output, ("gaussian_lab_texture",)),
            (sequential_output, ("dirichlet_m3",)),
            (svm_output, ("svm_linear", "svm_rbf")),
        ):
            write_csv(folder / "morphology_comparison.csv", [row for row in rows if row["model"] in names])
        if args.risk_comparison:
            gaussian_morphology_iou = next(
                row["iou"] for row in rows
                if row["model"] == gaussian["model"] and row["morphology"] == "open_then_close_3x3_blocks"
            )
            write_gaussian_comparison(gaussian_output, output / "fig4_ground_truth_overlay.png",
                                      gaussian_risks, gaussian_morphology_iou)


def main():
    parser = argparse.ArgumentParser(description="Run water segmentation experiments on Fig1–Fig4.")
    parser.add_argument("--images", type=Path, default=ROOT / "picture")
    parser.add_argument("--masks", type=Path, default=ROOT / "masks")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--morphology", action="store_true", help="Also compare common grid morphology")
    parser.add_argument("--risk-comparison", action="store_true",
                        help="Compare Bayes minimum-error, fixed FN cost 2, and training-image CV costs")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args)


if __name__ == "__main__":
    main()
