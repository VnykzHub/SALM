"""Build the two Kaggle datasets locally (run on your machine, internet only for `kaggle`).

    python scripts/kaggle_prepare.py            # builds data + signals, fills kaggle/upload_*
    kaggle datasets create -p kaggle/upload_code      # first time (then: datasets version -m msg)
    kaggle datasets create -p kaggle/upload_data
    kaggle kernels push -p kaggle/kernel
    kaggle kernels output vinayakm01/salm-training -p kaggle/output

Kaggle uploads a dataset flat, so the package is flattened: salm/data/build.py ->
salm--data--build.py; run_kernel.py reassembles it. Change the `vinayakm01` owner in
the three metadata files if needed.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OWNER = "vinayakm01"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="default: data_full if it exists, else data")
    a = ap.parse_args()
    if not (ROOT / "data" / "train.jsonl").exists():
        subprocess.check_call([sys.executable, "-m", "salm.data.build", "--out", "data"], cwd=ROOT)
    if a.data is None and ((ROOT / "data" / "tier2.jsonl").exists() or (ROOT / "data" / "tier3.jsonl").exists()):
        subprocess.check_call([sys.executable, "-m", "salm.data.merge", "--data", "data", "--out", "data_full"], cwd=ROOT)
    data = ROOT / (a.data or ("data_full" if (ROOT / "data_full" / "train.jsonl").exists() else "data"))
    print(f"using dataset: {data}")
    if not (data / "signals.pkl").exists():
        subprocess.check_call([sys.executable, "-m", "salm.signals", "--data", str(data)], cwd=ROOT)

    code = ROOT / "kaggle" / "upload_code"
    if code.exists():
        shutil.rmtree(code)
    code.mkdir(parents=True)
    for f in sorted((ROOT / "salm").rglob("*.py")):
        if "__pycache__" in f.parts:
            continue
        rel = f.relative_to(ROOT).with_suffix("")
        shutil.copy2(f, code / ("--".join(rel.parts) + ".py"))
    json.dump({"title": "SALM code", "id": f"{OWNER}/salm-code", "licenses": [{"name": "unknown"}]},
              open(code / "dataset-metadata.json", "w"), indent=1)

    up = ROOT / "kaggle" / "upload_data"
    if up.exists():
        shutil.rmtree(up)
    up.mkdir(parents=True)
    for name in ["train.jsonl", "test_in.jsonl", "ood.jsonl", "signals.pkl", "build_report.json", "merge_report.json"]:
        if (data / name).exists():
            shutil.copy2(data / name, up / name)
    json.dump({"title": "SALM data", "id": f"{OWNER}/salm-data", "licenses": [{"name": "unknown"}]},
              open(up / "dataset-metadata.json", "w"), indent=1)
    # resume kernel: same script, plus salm-training's output (runs/) as an input
    rk = ROOT / "kaggle" / "kernel_resume"
    rk.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "kaggle" / "kernel" / "run_kernel.py", rk / "run_kernel.py")
    meta = json.load(open(ROOT / "kaggle" / "kernel" / "kernel-metadata.json"))
    meta.update(id=f"{OWNER}/salm-training-resume", title="SALM training resume",
                kernel_sources=[f"{OWNER}/salm-training"])
    json.dump(meta, open(rk / "kernel-metadata.json", "w"), indent=2)
    print(f"code files: {len(list(code.glob('*.py')))}  data files: {len(list(up.iterdir()))}")
    print(__doc__)


if __name__ == "__main__":
    main()
