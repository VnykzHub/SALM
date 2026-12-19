"""Collect every runs/*/phase*.eval_*.json into one table (runs/summary.md + .json)."""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    a = ap.parse_args()
    root = Path(a.runs)
    rows = []
    for f in sorted(root.glob("*/*.eval_*.json")):
        res = json.load(open(f))
        for split, r in res.items():
            rows.append({"run": f.parent.name, "ckpt": f.name.split(".")[0], "split": split,
                         "exact": r["exact_match"], "substring": r["substring_match"],
                         "out_tokens": r["mean_output_tokens"],
                         "top_signal": max(r["audit"]["mass"], key=r["audit"]["mass"].get) if "audit" in r else ""})
    json.dump(rows, open(root / "summary.json", "w"), indent=1)
    lines = ["| run | ckpt | split | exact | substring | out tokens | top signal |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['run']} | {r['ckpt']} | {r['split']} | {r['exact']:.3f} | {r['substring']:.3f} | "
              f"{r['out_tokens']:.0f} | {r['top_signal']} |" for r in rows]
    (root / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
