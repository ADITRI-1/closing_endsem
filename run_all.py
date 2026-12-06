"""Runs the end-term pipeline from the raw file."""
from src import data


def main():
    prep = data.prepare()
    s, m = prep["split"], prep["meta"]
    print(f"raw rows {prep['raw']['rows']:,} -> clean rows {prep['clean']['rows']:,}")
    print(f"train days {s['train_days']}: {s['train_rows']:,} rows x {prep['encoded']['n_features']} features")
    print(f"test days  {s['test_days']}: {s['test_rows']:,} rows")
    print(f"target clip bounds (training days): {m['winsor_bounds'][0]:.2f} to {m['winsor_bounds'][1]:.2f} bps")


if __name__ == "__main__":
    main()
