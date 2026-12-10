
from pathlib import Path
import csv

import numpy as np
import zarr

BASE_DIR = Path(__file__).resolve().parent.parent
EVAL_PATH = BASE_DIR / "data" / "raw" / "ndws" / "eval.zarr"
OUTPUT_DIR = BASE_DIR / "outputs" / "model_comparison"
OUTPUT_PATH = OUTPUT_DIR / "persistence_metrics.csv"

def calculate_metrics(tp, fp, fn, tn):
    def safe_divide(numerator, denominator):
        return numerator / denominator if denominator > 0 else 0.0

    return {
        "IoU": safe_divide(tp, tp + fp + fn),
        "Dice": safe_divide(2 * tp, 2 * tp + fp + fn),
        "Precision": safe_divide(tp, tp + fp),
        "Recall": safe_divide(tp, tp + fn),
        "Accuracy": safe_divide(tp + tn, tp + tn + fp + fn),
    }

def main():
    if not EVAL_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {EVAL_PATH}"
        )

    dataset = zarr.open_group(str(EVAL_PATH), mode="r")

    required_channels = ["PrevFireMask", "FireMask"]
    for channel in required_channels:
        if channel not in dataset:
            raise ValueError(f"Missing channel: {channel}")

    sample_count = dataset["FireMask"].shape[0]

    if dataset["PrevFireMask"].shape != dataset["FireMask"].shape:
        raise ValueError("Fire mask shapes do not match.")

    tp = fp = fn = tn = 0
    unknown_previous_pixels = 0
    valid_pixel_count = 0

    print("FIRECOMMANDER - PERSISTENCE BASELINE")
    print("=" * 50)
    print("Evaluation samples:", sample_count)

    for index in range(sample_count):
        previous = np.asarray(
            dataset["PrevFireMask"][index],
            dtype=np.float32
        )

        target = np.asarray(
            dataset["FireMask"][index],
            dtype=np.float32
        )

        valid = np.isfinite(target) & np.isin(
            target, [0.0, 1.0]
        )

        actual_fire = target == 1.0

        # Predict fire where it was detected previously.
        # Unknown previous observations are treated as no fire.
        predicted_fire = previous == 1.0

        unknown_previous = (
            (previous == -1.0) | ~np.isfinite(previous)
        )

        unknown_previous_pixels += int(
            np.count_nonzero(unknown_previous & valid)
        )

        valid_pixel_count += int(np.count_nonzero(valid))

        tp += int(np.count_nonzero(
            predicted_fire & actual_fire & valid
        ))

        fp += int(np.count_nonzero(
            predicted_fire & ~actual_fire & valid
        ))

        fn += int(np.count_nonzero(
            ~predicted_fire & actual_fire & valid
        ))

        tn += int(np.count_nonzero(
            ~predicted_fire & ~actual_fire & valid
        ))

        if (index + 1) % 250 == 0:
            print(f"Processed {index + 1}/{sample_count} samples")

    metrics = calculate_metrics(tp, fp, fn, tn)

    print("\nCONFUSION COUNTS")
    print(f"TP: {tp}")
    print(f"FP: {fp}")
    print(f"FN: {fn}")
    print(f"TN: {tn}")

    print("\nEVALUATION METRICS")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nDATA QUALITY")
    print("Valid target pixels:", valid_pixel_count)
    print("Unknown previous pixels:", unknown_previous_pixels)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    result = {
        "Model": "Persistence",
        "EvaluationSamples": sample_count,
        "ValidPixels": valid_pixel_count,
        "UnknownPreviousPixels": unknown_previous_pixels,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        **metrics,
    }

    with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=result.keys())
        writer.writeheader()
        writer.writerow(result)

    print(f"\nResults saved to: {OUTPUT_PATH}")
    print("Persistence baseline completed successfully.")

if __name__ == "__main__":
    main()