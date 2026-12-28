"""Download benchmark datasets and the retrieval corpus; write a provenance manifest.

Large files go to MEDX_DATA_DIR (default C:/medagentx_data) so OneDrive does not sync them.
The manifest (data/research/MANIFEST.json) is small and committed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from huggingface_hub import HfApi  # noqa: E402

DATA_DIR = os.environ.get("MEDX_DATA_DIR", r"C:\medagentx_data")
os.environ.setdefault("HF_HOME", os.path.join(DATA_DIR, "hf"))

# name -> (hf repo, config, license note)
SOURCES = {
    "medqa": ("GBaker/MedQA-USMLE-4-options", None, "MIT (MedQA, Jin et al. 2021)"),
    "pubmedqa": ("qiaojin/PubMedQA", "pqa_labeled", "MIT (Jin et al. 2019)"),
    "medmcqa": ("openlifescienceai/medmcqa", None, "Apache-2.0 (Pal et al. 2022)"),
    "textbooks": ("MedRAG/textbooks", None, "Open textbook snippets from MedQA (MedRAG, Xiong et al. 2024)"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(SOURCES))
    ap.add_argument("--manifest", default="data/research/MANIFEST.json")
    args = ap.parse_args()

    from datasets import load_dataset

    api = HfApi()
    out_dir = os.path.join(DATA_DIR, "datasets")
    os.makedirs(out_dir, exist_ok=True)
    manifest: dict = {}
    if os.path.exists(args.manifest):
        with open(args.manifest, encoding="utf-8") as f:
            manifest = json.load(f)

    for name in args.only:
        repo, config, lic = SOURCES[name]
        info = api.dataset_info(repo)
        ds = load_dataset(repo, config, cache_dir=os.path.join(DATA_DIR, "hf"))
        splits = {}
        for split, d in ds.items():
            path = os.path.join(out_dir, f"{name}_{split}.jsonl")
            d.to_json(path, force_ascii=False)
            splits[split] = {"rows": len(d), "path": path}
        manifest[name] = {
            "hf_repo": repo,
            "config": config,
            "revision_sha": info.sha,
            "license": lic,
            "splits": splits,
            "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        print(name, {k: v["rows"] for k, v in splits.items()})

    os.makedirs(os.path.dirname(args.manifest), exist_ok=True)
    with open(args.manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


if __name__ == "__main__":
    main()
