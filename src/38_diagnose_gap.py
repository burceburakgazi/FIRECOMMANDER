"""FIRECOMMANDER | Step 38. Why is eval.zarr Dice far below dev500? Diagnosis only.

    python src/38_diagnose_gap.py

Finds training tiles that cover the same ground as a dev500 / eval tile, including
shifted crops, and whether a training input already shows the query's next-day
fire. Nothing is trained or selected. eval.zarr findings must not tune a model.
"""
import importlib
from collections import defaultdict

import numpy as np
import torch
import zarr
from numpy.lib.stride_tricks import sliding_window_view

final = importlib.import_module("37_final_eval")

PATCH = 8
ANCHORS = ((4, 4), (4, 52), (52, 4), (52, 52), (28, 28), (16, 40), (40, 16))


def read(split, key, ids=None):
    array = zarr.open_group(str(final.NDWS / f"{split}.zarr"), mode="r")[key]
    if ids is None:
        return np.asarray(array[:])
    return array.get_orthogonal_selection((ids, slice(None), slice(None)))


def overlaps(query, train):
    """For each query tile: set of (train tile, dy, dx) with identical overlapping elevation."""
    wanted = defaultdict(list)
    for q, tile in enumerate(query):
        for y, x in ANCHORS:
            patch = tile[y:y + PATCH, x:x + PATCH]
            if patch.max() - patch.min() >= 5:  # skip flat ground and water
                wanted[patch.tobytes()].append((q, y, x))
    found = [set() for _ in query]
    for t, tile in enumerate(train):
        windows = sliding_window_view(tile, (PATCH, PATCH))
        for y in range(windows.shape[0]):
            for x in range(windows.shape[1]):
                for q, qy, qx in wanted.get(windows[y, x].tobytes(), ()):
                    dy, dx = y - qy, x - qx  # train = query + offset
                    if (t, dy, dx) in found[q]:
                        continue
                    a, b = shared(dy, dx)
                    if (b[0].stop - b[0].start) * (b[1].stop - b[1].start) >= 256 \
                            and np.array_equal(query[q][b], tile[a]):
                        found[q].add((t, dy, dx))
    return found


def shared(dy, dx):
    """Slices of the common area in (train, query) coordinates."""
    def one(d):
        return slice(max(d, 0), 64 + min(d, 0)), slice(max(-d, 0), 64 + min(-d, 0))
    (ty, qy), (tx, qx) = one(dy), one(dx)
    return (ty, tx), (qy, qx)


def next_day_seen(matches, fire, train_previous):
    """True if a training input holds at least 80% of the query's next-day fire."""
    result = np.zeros(len(fire), bool)
    for q, found in enumerate(matches):
        total = np.count_nonzero(fire[q] == 1)
        if total < 5:
            continue
        for t, dy, dx in found:
            a, b = shared(dy, dx)
            target = fire[q][b] == 1
            source = train_previous[t][a] == 1
            hit = np.count_nonzero(target & source)
            union = np.count_nonzero(target | source)
            if hit >= 0.8 * total and hit >= 0.8 * union:
                result[q] = True
                break
    return result


def same_day(matches, weather, train_weather):
    """Training tiles on shared ground whose weather is identical there, i.e. the same date."""
    result = []
    for q, found in enumerate(matches):
        same = []
        for t, dy, dx in found:
            a, b = shared(dy, dx)
            if all(np.array_equal(weather[k][q][b], train_weather[k][t][a]) for k in weather):
                same.append((t, dy, dx))
        result.append(same)
    return result


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(final.S33 / "split_plan.npz", allow_pickle=False) as f:
        train_ids, dev_ids = f["train_indices"], f["dev500"]
    train_elevation = read("train", "elevation", train_ids)
    train_previous = read("train", "PrevFireMask", train_ids)
    train_fire = read("train", "FireMask", train_ids)
    weather_keys = ("tmmx", "tmmn", "sph", "vs")
    train_weather = {k: read("train", k, train_ids) for k in weather_keys}

    for name, split, ids in (("dev500", "train", dev_ids), ("eval", "eval", None)):
        matches = overlaps(read(split, "elevation", ids), train_elevation)
        fire = read(split, "FireMask", ids)
        leaked = next_day_seen(matches, fire, train_previous)
        dated = same_day(matches, {k: read(split, k, ids) for k in weather_keys}, train_weather)
        today = np.array([bool(m) for m in dated])
        answered = next_day_seen(dated, fire, train_fire)
        exact = np.array([any(dy == 0 and dx == 0 for _, dy, dx in m) for m in matches])
        any_ground = np.array([bool(m) for m in matches])

        x, truth, valid = final.load(split, ids)
        counts = final.counts(final.ensemble(x, device) >= np.float32(final.THRESHOLD), truth, valid)

        print(f"\n{name}: {len(matches)} tiles")
        for label, mask in (
            ("all", np.ones(len(matches), bool)),
            ("same crop in training", exact),
            ("only shifted crop in training", any_ground & ~exact),
            ("no shared ground", ~any_ground),
            ("next-day fire visible in a training input", leaked),
            ("next-day fire not visible", ~leaked),
            ("same-date neighbour in training", today),
            ("no same-date neighbour", ~today),
            ("answer is in a training LABEL", answered),
            ("answer not in training labels", ~answered),
        ):
            if mask.any():
                m = final.metrics(counts[mask])
                print(f"  {label:<42} n={mask.sum():<5} ({100 * mask.mean():5.1f}%) "
                      f"Dice={m['Dice']:.4f} P={m['Precision']:.3f} R={m['Recall']:.3f}")


if __name__ == "__main__":
    main()
