"""External-validation imaging evaluation.

Perception model: TorchXRayVision DenseNet121 trained on CheXpert only ("densenet121-res224-chex").
Test data: NIH ChestX-ray14 (different institution), first official-test parquet shard (6,399 images).
Because the model never saw NIH data, results are external validation, not training-set performance.

Protocol: 25% of images (seeded) form a dev split used only to choose each finding's operating
threshold (Youden J). The remaining 75% are the test split. We also report fail-closed behaviour:
(1) images failing the pre-inference quality gate are not scored, and (2) scores within +/-band of the
threshold are deferred to a human instead of decided.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.research.imaging import abstain_band_metrics, sens_spec, youden_threshold  # noqa: E402

DATA = os.environ.get("MEDX_DATA_DIR", r"C:\medagentx_data")
SHARD = os.path.join(DATA, "datasets", "nih", "data", "test-00000-of-00004.parquet")
NIH_NAMES = ["No Finding", "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule",
             "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis",
             "Pleural_Thickening", "Hernia"]
TARGETS = ["Pneumothorax", "Pneumonia", "Edema", "Effusion", "Cardiomegaly", "Consolidation", "Atelectasis"]
# TorchXRayVision uses "Effusion"/"Pneumonia" etc. with the same spellings as NIH for these targets.


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="debug: evaluate only first N images")
    ap.add_argument("--band", type=float, default=0.05)
    ap.add_argument("--out", default="research/evaluation_results/imaging_eval.json")
    ap.add_argument("--cache", default=os.path.join(DATA, "imaging_scores.npz"))
    args = ap.parse_args()

    import pyarrow.parquet as pq
    import torch
    import torchvision
    import torchxrayvision as xrv
    from PIL import Image
    from sklearn.metrics import roc_auc_score

    from src.multimodal.ingestion import MedicalImageIngestion

    table = pq.read_table(SHARD)
    n_total = table.num_rows if not args.limit else min(args.limit, table.num_rows)
    labels_raw = table.column("labels").to_pylist()[:n_total]
    images = table.column("image").to_pylist()[:n_total]

    model = xrv.models.DenseNet(weights="densenet121-res224-chex").eval()
    tfm = torchvision.transforms.Compose([xrv.datasets.XRayCenterCrop(), xrv.datasets.XRayResizer(224)])
    qc = MedicalImageIngestion()

    if os.path.exists(args.cache) and not args.limit:
        z = np.load(args.cache, allow_pickle=True)
        scores, qc_ok = z["scores"], z["qc_ok"]
    else:
        scores = np.full((n_total, len(model.pathologies)), np.nan, dtype=np.float32)
        qc_ok = np.zeros(n_total, dtype=bool)
        torch.set_num_threads(os.cpu_count() or 8)
        for i, im in enumerate(images):
            pil = Image.open(io.BytesIO(im["bytes"])).convert("L")
            qc_ok[i] = qc.validate_image_quality(pil).is_acceptable
            if not qc_ok[i]:
                continue  # fail closed: rejected studies are never scored
            arr = xrv.datasets.normalize(np.array(pil).astype(np.float32), 255)[None, ...]
            x = torch.from_numpy(tfm(arr)).unsqueeze(0).float()
            with torch.no_grad():
                scores[i] = model(x)[0].numpy()
            if (i + 1) % 500 == 0:
                print(f"{i + 1}/{n_total}", flush=True)
        if not args.limit:
            np.savez(args.cache, scores=scores, qc_ok=qc_ok)

    idx = list(range(n_total))
    random.Random(7).shuffle(idx)
    cut = int(0.25 * n_total)
    dev_idx, test_idx = idx[:cut], idx[cut:]

    result = {
        "model": "torchxrayvision densenet121-res224-chex (CheXpert only)",
        "data": "NIH ChestX-ray14, official test split, parquet shard 0 (resized 300px)",
        "n_images": n_total, "qc_rejected": int((~qc_ok).sum()), "dev": len(dev_idx), "test": len(test_idx),
        "band": args.band, "findings": {},
    }
    for name in TARGETS:
        if name not in model.pathologies:
            continue
        col = model.pathologies.index(name)
        k = NIH_NAMES.index(name)
        y = np.array([1 if k in labels_raw[i] else 0 for i in range(n_total)])

        def usable(ii):
            return [i for i in ii if qc_ok[i] and not np.isnan(scores[i, col])]

        d, t = usable(dev_idx), usable(test_idx)
        if sum(y[d]) == 0 or sum(y[t]) == 0:
            continue
        thr = youden_threshold([float(scores[i, col]) for i in d], [int(y[i]) for i in d])
        s_t = [float(scores[i, col]) for i in t]
        y_t = [int(y[i]) for i in t]
        auc = roc_auc_score(y_t, s_t)
        rng = np.random.default_rng(0)
        boots = []
        for _ in range(500):
            b = rng.integers(0, len(t), len(t))
            yb = np.array(y_t)[b]
            if yb.min() != yb.max():
                boots.append(roc_auc_score(yb, np.array(s_t)[b]))
        result["findings"][name] = {
            "n_test": len(t), "n_pos": int(sum(y_t)), "n_neg": int(len(y_t) - sum(y_t)),
            "auroc": auc, "auroc_ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "threshold_from_dev": thr,
            "operating_point": sens_spec(s_t, y_t, thr),
            "fail_closed_deferral": abstain_band_metrics(s_t, y_t, thr, args.band),
        }
        f = result["findings"][name]
        print(f"{name}: AUROC {auc:.3f} sens {f['operating_point']['sensitivity']:.3f} "
              f"spec {f['operating_point']['specificity']:.3f} (n+={f['n_pos']})", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, default=float)


if __name__ == "__main__":
    main()
