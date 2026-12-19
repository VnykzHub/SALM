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
    data = ROOT / "data"
    if not (data / "train.jsonl").exists():
        subprocess.check_call([sys.executable, "-m", "salm.data.build", "--out", str(data)], cwd=ROOT)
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
    for name in ["train.jsonl", "test_in.jsonl", "ood.jsonl", "signals.pkl", "build_report.json"]:
        shutil.copy2(data / name, up / name)
    json.dump({"title": "SALM data", "id": f"{OWNER}/salm-data", "licenses": [{"name": "unknown"}]},
              open(up / "dataset-metadata.json", "w"), indent=1)
    print(f"code files: {len(list(code.glob('*.py')))}  data files: {len(list(up.iterdir()))}")
    print(__doc__)


if __name__ == "__main__":
    main()
