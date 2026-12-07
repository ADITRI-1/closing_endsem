"""Runs the end-term pipeline from the raw file.

python run_all.py           every stage that has not run yet
python run_all.py prep|full|runs|timing|figures   one stage
"""
import json
import sys

from src import data
from src.config import PROCESSED, RESULTS


def stage_prep():
    prep = data.prepare()
    s, m = prep["split"], prep["meta"]
    print(f"raw rows {prep['raw']['rows']:,} -> clean rows {prep['clean']['rows']:,}")
    print(f"train days {s['train_days']}: {s['train_rows']:,} rows x {prep['encoded']['n_features']} features")
    print(f"test days  {s['test_days']}: {s['test_rows']:,} rows")
    print(f"target clip bounds (training days): {m['winsor_bounds'][0]:.2f} to {m['winsor_bounds'][1]:.2f} bps")


def main():
    from src import experiments, figures
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which == "prep" or (which == "all" and not PROCESSED.exists()):
        stage_prep()
    if which in ("full", "runs", "timing", "all"):
        train, Xtr, ytr, Xte, yte = experiments.load()
        if which == "full" or not (RESULTS / "full.json").exists():
            res = experiments.full(train, Xtr, ytr, Xte, yte)
            print(json.dumps({k: res[k] for k in ("rounds", "train_seconds", "test", "others")}, indent=1))
        del train
        if which in ("runs", "all"):
            experiments.run(Xtr, ytr, Xte, yte, json.loads((RESULTS / "full.json").read_text()))
        if which == "timing" or (which == "all" and not (RESULTS / "timing.jsonl").exists()):
            from src import timing
            timing.run(Xtr, ytr, json.loads((RESULTS / "full.json").read_text()))
    if which in ("figures", "all"):
        figures.make_all()


if __name__ == "__main__":
    main()
