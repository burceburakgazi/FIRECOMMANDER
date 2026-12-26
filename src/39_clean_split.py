"""FIRECOMMANDER | Step 39. Leak-free split of train.zarr.

    python src/39_clean_split.py

Two tiles share a group when they cover common ground (shifted crops included)
and either carry identical weather there (same date) or one tile's next-day fire
is the other's previous-day fire (consecutive days). A group never crosses
partitions. eval.zarr is not opened.
"""
import importlib
from pathlib import Path

import numpy as np

gap = importlib.import_module("38_diagnose_gap")

ROOT = Path(__file__).resolve().parent.parent
PATH = ROOT / "outputs" / "clean_split" / "split_v1.npz"
SIZES = (("dev", 1500), ("stop", 500), ("threshold", 500))
WEATHER = ("tmmx", "tmmn", "sph", "vs")


def continues(fire, previous, a, b):
    """The next-day fire of one tile matches the previous-day fire of the other."""
    target, source = fire[a[0]][a[1]] == 1, previous[b[0]][b[1]] == 1
    union = np.count_nonzero(target | source)
    hit = np.count_nonzero(target & source)
    return hit >= 5 and hit >= 0.8 * union


def main():
    elevation = gap.read("train", "elevation")
    fire = gap.read("train", "FireMask")
    previous = gap.read("train", "PrevFireMask")
    weather = {k: gap.read("train", k) for k in WEATHER}
    print("Finding shared ground (a few minutes)...", flush=True)
    matches = gap.overlaps(elevation, elevation)

    parent = np.arange(len(elevation))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for q, found in enumerate(matches):
        for t, dy, dx in found:
            if t == q or root(q) == root(t):
                continue
            in_t, in_q = gap.shared(dy, dx)
            if (all(np.array_equal(weather[k][q][in_q], weather[k][t][in_t]) for k in WEATHER)
                    or continues(fire, previous, (q, in_q), (t, in_t))
                    or continues(fire, previous, (t, in_t), (q, in_q))):
                parent[root(q)] = root(t)

    roots = np.array([root(i) for i in range(len(elevation))])
    names, sizes = np.unique(roots, return_counts=True)
    print(f"Groups: {len(names)} | largest: {sizes.max()} tiles | single tiles: {(sizes == 1).sum()}")

    order = np.random.default_rng(3900).permutation(len(names))
    parts = {name: [] for name, _ in SIZES}
    parts["train_pool"] = []
    for j in order:
        members = np.flatnonzero(roots == names[j])
        name = next((n for n, size in SIZES
                     if len(parts[n]) < size and len(members) <= size // 5), "train_pool")
        parts[name].extend(members.tolist())
    parts = {k: np.sort(np.array(v, dtype=np.int64)) for k, v in parts.items()}

    assert sum(len(v) for v in parts.values()) == len(elevation)
    for name, ids in parts.items():
        others = np.concatenate([v for k, v in parts.items() if k != name])
        assert not set(roots[ids]) & set(roots[others]), f"group crosses {name}"
        print(f"{name:<11} {len(ids):>6} tiles")

    # Independent check with the Step 38 criteria.
    train, dev = parts["train_pool"], parts["dev"]
    lookup = {int(i): j for j, i in enumerate(train)}
    dev_matches = [{(lookup[t], dy, dx) for t, dy, dx in matches[i] if t in lookup} for i in dev]
    dated = gap.same_day(dev_matches, {k: v[dev] for k, v in weather.items()},
                         {k: v[train] for k, v in weather.items()})
    seen = gap.next_day_seen(dev_matches, fire[dev], previous[train])
    print(f"Check | dev tiles with a same-date training tile: {sum(map(bool, dated))}")
    print(f"Check | dev next-day fire visible in a training input: {seen.sum()}")

    PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(PATH, **parts)
    print("Saved", PATH)


if __name__ == "__main__":
    main()
