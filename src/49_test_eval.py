"""FIRECOMMANDER | Step 49. One-time evaluation on test.zarr, never used before.

    python src/49_test_eval.py

First counts how many test tiles share ground or date with the tiles used to
train, stop and calibrate the models. Then runs the frozen Step 45 evaluation.
No model, threshold or rule was chosen with test.zarr, and the script refuses to
run a second time.
"""
import importlib
import json

import numpy as np

final = importlib.import_module("37_final_eval")
gap = importlib.import_module("38_diagnose_gap")
clean = importlib.import_module("40_train_clean")
frozen = importlib.import_module("45_final_clean_eval")

OUT = final.ROOT / "outputs" / "final_test"
WEATHER = ("tmmx", "tmmn", "sph", "vs")


def overlap():
    """Shares of test tiles that have a relative among the tiles the models used."""
    with np.load(clean.SPLIT, allow_pickle=False) as f:
        used = np.sort(np.concatenate([f[k] for k in ("train_pool", "stop", "threshold")]))
    matches = gap.overlaps(gap.read("test", "elevation"), gap.read("train", "elevation", used))
    dated = gap.same_day(matches, {k: gap.read("test", k) for k in WEATHER},
                         {k: gap.read("train", k, used) for k in WEATHER})
    fire = gap.read("test", "FireMask")
    seen = gap.next_day_seen(matches, fire, gap.read("train", "PrevFireMask", used))
    answered = gap.next_day_seen(dated, fire, gap.read("train", "FireMask", used))
    return dict(
        SharedGround=float(np.mean([bool(m) for m in matches])),
        SameDate=float(np.mean([bool(m) for m in dated])),
        NextDayFireInATrainingInput=float(seen.mean()),
        AnswerInATrainingLabel=float(answered.mean()))


def main():
    if (OUT / "result.json").exists():
        raise SystemExit(f"Already evaluated: {OUT / 'result.json'}")
    shared = overlap()
    print("Overlap with the tiles the models used:", shared, flush=True)
    result = dict(Overlap=shared, **frozen.evaluate("test"))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
