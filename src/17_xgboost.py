"""XGBoost benchmark for FIRECOMMANDER next-day wildfire prediction.

Uses the same NDWS training sample, validation threshold grid, and held-out
pixel-level evaluation procedure as Logistic Regression and Random Forest.
"""

from pathlib import Path
import csv
import importlib.util

import numpy as np
from xgboost import XGBClassifier


BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
NDWS_DIR = BASE_DIR / "data" / "raw" / "ndws"
STATS_PATH = BASE_DIR / "data" / "processed" / "ndws" / "preliminary_channel_statistics.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "model_comparison"
MODEL_DIR = BASE_DIR / "models"

RANDOM_SEED = 42
TRAIN_IMAGES = 600
VALIDATION_IMAGES = 120
N_ESTIMATORS = 160
MAX_DEPTH = 5
LEARNING_RATE = 0.08


def load_comparison_helpers():
    """Use the exact sampling and metric functions of the existing baselines."""
    script_path = SRC_DIR / "15_logistic_regression.py"
    if not script_path.is_file():
        raise FileNotFoundError(f"Missing comparison script: {script_path}")

    spec = importlib.util.spec_from_file_location("logistic_helpers", script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load comparison helpers: {script_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    helpers = load_comparison_helpers()
    dataset_class = helpers.load_dataset_class()
    train_dataset = dataset_class(NDWS_DIR / "train.zarr", STATS_PATH)
    eval_dataset = dataset_class(NDWS_DIR / "eval.zarr", STATS_PATH)

    if TRAIN_IMAGES + VALIDATION_IMAGES > len(train_dataset):
        raise ValueError("Not enough NDWS training images for this experiment.")

    # Keep the exact random split and subsequent pixel sampling procedure.
    rng = np.random.default_rng(RANDOM_SEED)
    shuffled_indices = rng.permutation(len(train_dataset))
    train_indices = shuffled_indices[:TRAIN_IMAGES]
    validation_indices = shuffled_indices[
        TRAIN_IMAGES:TRAIN_IMAGES + VALIDATION_IMAGES
    ]

    print("FIRECOMMANDER - XGBOOST")
    print("=" * 50)
    print("Training images:", len(train_indices))
    print("Validation images:", len(validation_indices))
    print("Held-out evaluation images:", len(eval_dataset))
    print("Boosting rounds:", N_ESTIMATORS)
    print("Maximum tree depth:", MAX_DEPTH)

    X_train, y_train = helpers.make_training_data(
        train_dataset, train_indices, rng
    )
    positive_count = int(np.count_nonzero(y_train == 1))
    negative_count = int(np.count_nonzero(y_train == 0))
    if positive_count == 0 or negative_count == 0:
        raise ValueError("Training pixels must include both classes.")

    # Compensate for class imbalance in the sampled training pixels.
    positive_weight = negative_count / positive_count
    print("Training pixels:", len(y_train))
    print("Positive training pixels:", positive_count)
    print(f"Positive class weight: {positive_weight:.4f}")

    model = XGBClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        learning_rate=LEARNING_RATE,
        subsample=0.85,
        colsample_bytree=0.90,
        min_child_weight=5,
        reg_lambda=2.0,
        scale_pos_weight=positive_weight,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=4,
        random_state=RANDOM_SEED,
    )

    print("\nTraining XGBoost...")
    model.fit(X_train, y_train)
    print("Training completed.")

    # Choose the classification threshold using validation images only.
    print("\nSelecting prediction threshold on validation images...")
    thresholds = helpers.THRESHOLDS
    val_tp, val_fp, val_fn, _ = helpers.counts_at_thresholds(
        model, train_dataset, validation_indices, thresholds
    )
    validation_dice = np.divide(
        2 * val_tp,
        2 * val_tp + val_fp + val_fn,
        out=np.zeros(len(thresholds), dtype=float),
        where=(2 * val_tp + val_fp + val_fn) > 0,
    )
    best_index = int(np.argmax(validation_dice))
    threshold = float(thresholds[best_index])
    best_validation_dice = float(validation_dice[best_index])
    print(f"Selected threshold: {threshold:.3f}")
    print(f"Validation Dice: {best_validation_dice:.4f}")

    print("\nEvaluating the held-out NDWS evaluation partition...")
    tp_values, fp_values, fn_values, tn_values = helpers.counts_at_thresholds(
        model, eval_dataset, range(len(eval_dataset)), [threshold]
    )
    tp, fp, fn, tn = (
        int(tp_values[0]),
        int(fp_values[0]),
        int(fn_values[0]),
        int(tn_values[0]),
    )

    results = {
        "Model": "XGBoost",
        "EvaluationSamples": len(eval_dataset),
        "ValidPixels": tp + fp + fn + tn,
        "Threshold": threshold,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "IoU": helpers.safe_divide(tp, tp + fp + fn),
        "Dice": helpers.safe_divide(2 * tp, 2 * tp + fp + fn),
        "Precision": helpers.safe_divide(tp, tp + fp),
        "Recall": helpers.safe_divide(tp, tp + fn),
        "Accuracy": helpers.safe_divide(tp + tn, tp + fp + fn + tn),
        "ValidationDice": best_validation_dice,
        "TrainingImages": len(train_indices),
        "TrainingPixels": len(y_train),
        "Trees": N_ESTIMATORS,
        "MaxDepth": MAX_DEPTH,
        "LearningRate": LEARNING_RATE,
    }

    print("\nHELD-OUT EVALUATION RESULTS")
    for name, value in results.items():
        if isinstance(value, float):
            print(f"{name}: {value:.4f}")
        else:
            print(f"{name}: {value}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "xgboost_metrics.csv"
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results.keys())
        writer.writeheader()
        writer.writerow(results)

    model_path = MODEL_DIR / "xgboost_baseline.json"
    model.save_model(str(model_path))

    print(f"\nMetrics saved to: {output_path}")
    print(f"Model saved to: {model_path}")
    print("XGBoost benchmark completed successfully.")


if __name__ == "__main__":
    main()
