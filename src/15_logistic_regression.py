from pathlib import Path
import csv
import importlib.util

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression


BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
NDWS_DIR = BASE_DIR / "data" / "raw" / "ndws"
STATS_PATH = BASE_DIR / "data" / "processed" / "ndws" / "preliminary_channel_statistics.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "model_comparison"
MODEL_DIR = BASE_DIR / "models"

RANDOM_SEED = 42
TRAIN_IMAGES = 600
VALIDATION_IMAGES = 120
MAX_POSITIVES_PER_IMAGE = 128
MAX_NEGATIVES_PER_IMAGE = 256
THRESHOLDS = np.concatenate((np.arange(0.05, 1.0, 0.05), [0.975, 0.99]))


def load_dataset_class():
    path = SRC_DIR / "10_ndws_dataloader.py"
    spec = importlib.util.spec_from_file_location("ndws_dataloader", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load dataset module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.NDWSDataset


def flatten_sample(sample):
    x, y, valid_mask = sample
    features = x.numpy().reshape(x.shape[0], -1).T
    labels = y.numpy().reshape(-1)
    valid = valid_mask.numpy().reshape(-1) > 0
    return features, labels, valid


def make_training_data(dataset, indices, rng):
    feature_batches = []
    label_batches = []

    for position, index in enumerate(indices, start=1):
        features, labels, valid = flatten_sample(dataset[int(index)])
        positive = np.flatnonzero(valid & (labels == 1))
        negative = np.flatnonzero(valid & (labels == 0))

        positive_sample = rng.choice(
            positive,
            size=min(len(positive), MAX_POSITIVES_PER_IMAGE),
            replace=False,
        )
        negative_sample = rng.choice(
            negative,
            size=min(len(negative), MAX_NEGATIVES_PER_IMAGE),
            replace=False,
        )
        selected = np.concatenate((positive_sample, negative_sample))
        if selected.size:
            feature_batches.append(features[selected])
            label_batches.append(labels[selected].astype(np.int8))

        if position % 100 == 0:
            print(f"Prepared {position}/{len(indices)} training images")

    X = np.concatenate(feature_batches, axis=0)
    y = np.concatenate(label_batches, axis=0)
    return X, y


def counts_at_thresholds(model, dataset, indices, thresholds):
    tp = np.zeros(len(thresholds), dtype=np.int64)
    fp = np.zeros(len(thresholds), dtype=np.int64)
    fn = np.zeros(len(thresholds), dtype=np.int64)
    tn = np.zeros(len(thresholds), dtype=np.int64)

    for position, index in enumerate(indices, start=1):
        features, labels, valid = flatten_sample(dataset[int(index)])
        if not np.any(valid):
            continue
        actual = labels[valid] == 1
        scores = model.predict_proba(features[valid])[:, 1]

        for j, threshold in enumerate(thresholds):
            predicted = scores >= threshold
            tp[j] += np.count_nonzero(predicted & actual)
            fp[j] += np.count_nonzero(predicted & ~actual)
            fn[j] += np.count_nonzero(~predicted & actual)
            tn[j] += np.count_nonzero(~predicted & ~actual)

        if position % 250 == 0:
            print(f"Evaluated {position}/{len(indices)} images")

    return tp, fp, fn, tn


def safe_divide(numerator, denominator):
    return float(numerator / denominator) if denominator else 0.0


def main():
    NDWSDataset = load_dataset_class()
    train_dataset = NDWSDataset(NDWS_DIR / "train.zarr", STATS_PATH)
    eval_dataset = NDWSDataset(NDWS_DIR / "eval.zarr", STATS_PATH)

    if TRAIN_IMAGES + VALIDATION_IMAGES > len(train_dataset):
        raise ValueError("The training partition has insufficient images.")

    rng = np.random.default_rng(RANDOM_SEED)
    shuffled = rng.permutation(len(train_dataset))
    train_indices = shuffled[:TRAIN_IMAGES]
    validation_indices = shuffled[TRAIN_IMAGES:TRAIN_IMAGES + VALIDATION_IMAGES]

    print("FIRECOMMANDER - LOGISTIC REGRESSION")
    print("=" * 50)
    print("Training images:", len(train_indices))
    print("Validation images:", len(validation_indices))
    print("Held-out evaluation images:", len(eval_dataset))

    X_train, y_train = make_training_data(train_dataset, train_indices, rng)
    if len(np.unique(y_train)) != 2:
        raise ValueError("Training data must contain fire and non-fire classes.")

    print("Training pixels:", len(y_train))
    print("Positive training pixels:", int(np.sum(y_train)))

    model = LogisticRegression(
        class_weight="balanced",
        solver="lbfgs",
        max_iter=400,
        random_state=RANDOM_SEED,
    )
    model.fit(X_train, y_train)

    print("\nSelecting prediction threshold on validation images...")
    val_tp, val_fp, val_fn, _ = counts_at_thresholds(
        model, train_dataset, validation_indices, THRESHOLDS
    )
    val_dice = np.divide(
        2 * val_tp,
        2 * val_tp + val_fp + val_fn,
        out=np.zeros(len(THRESHOLDS), dtype=float),
        where=(2 * val_tp + val_fp + val_fn) > 0,
    )
    best_index = int(np.argmax(val_dice))
    threshold = float(THRESHOLDS[best_index])
    print(f"Selected threshold: {threshold:.3f}")
    print(f"Validation Dice: {val_dice[best_index]:.4f}")

    print("\nEvaluating the held-out NDWS evaluation partition...")
    tp_array, fp_array, fn_array, tn_array = counts_at_thresholds(
        model, eval_dataset, range(len(eval_dataset)), [threshold]
    )
    tp, fp, fn, tn = map(int, (tp_array[0], fp_array[0], fn_array[0], tn_array[0]))

    results = {
        "Model": "LogisticRegression",
        "EvaluationSamples": len(eval_dataset),
        "ValidPixels": tp + fp + fn + tn,
        "Threshold": threshold,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "IoU": safe_divide(tp, tp + fp + fn),
        "Dice": safe_divide(2 * tp, 2 * tp + fp + fn),
        "Precision": safe_divide(tp, tp + fp),
        "Recall": safe_divide(tp, tp + fn),
        "Accuracy": safe_divide(tp + tn, tp + fp + fn + tn),
    }

    print("\nHELD-OUT EVALUATION RESULTS")
    for key, value in results.items():
        print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "logistic_regression_metrics.csv"
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results.keys())
        writer.writeheader()
        writer.writerow(results)

    joblib.dump(model, MODEL_DIR / "logistic_regression_baseline.joblib")
    print(f"\nMetrics saved to: {output_path}")
    print("Logistic regression baseline completed successfully.")


if __name__ == "__main__":
    main()
