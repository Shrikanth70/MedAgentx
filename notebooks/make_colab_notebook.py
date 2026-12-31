"""Generate notebooks/medagentx_colab.ipynb. Run: python notebooks/make_colab_notebook.py

Keeping the notebook source in a .py file makes it reviewable and lets us syntax-check every code cell.
"""
from __future__ import annotations

import ast
import json
import os

MD, CODE, BASH = "markdown", "code", "bash"
cells: list[tuple[str, str]] = []


def add(kind: str, src: str) -> None:
    cells.append((kind, src.strip("\n")))


add(MD, """
# MedAgentX: full evaluation on a Colab T4 GPU

Runs the whole protocol (MedQA, PubMedQA, MedMCQA; baselines B0-B5, B7; MedAgentX; ablations by replay) on the
**full** 125,847-passage corpus, and saves everything to your Google Drive.

**How to use**
1. `Runtime > Change runtime type > T4 GPU`. Keep this browser tab open while it runs.
2. Run the cells top to bottom (`Runtime > Run all` also works). Approve the Google Drive prompt.
3. If Colab disconnects, reconnect and run the cells again from the top. Finished work is on Drive and is skipped.
4. When the last cell finishes, download `medagentx_results.zip` from your Drive (or the browser download) and give it to the assistant.

Set the sample sizes in the next cell. Larger is slower: expect roughly 10-20 s per question for all 8 systems on a T4.
""")

add(CODE, """
# ---- settings you may change ----
N_MEDQA = 200        # test questions per benchmark (seeded sample; prefix-stable if you raise it later)
N_PUBMEDQA = 200
N_MEDMCQA = 200
N_DEV = 150          # MedQA dev questions used only to tune the ACMR thresholds
RUN_IMAGING = False  # NIH chest X-ray evaluation already exists from the laptop; leave False unless you want a re-run
BRANCH = "feature/research-eval"
REPO = "https://github.com/Shrikanth70/MedAgentx.git"   # public repo
""")

add(BASH, """
nvidia-smi --query-gpu=name,memory.total --format=csv
""")

add(CODE, """
# Google Drive holds data, index, model and results so a disconnect loses nothing.
from google.colab import drive
drive.mount("/content/drive")

import os
DATA = "/content/drive/MyDrive/medagentx_data"
RUNS = os.path.join(DATA, "runs")
os.makedirs(DATA, exist_ok=True)
os.makedirs(RUNS, exist_ok=True)
os.environ["MEDX_DATA_DIR"] = DATA
os.environ["HF_HOME"] = os.path.join(DATA, "hf")
os.environ["BRANCH"] = BRANCH   # read by the bash cells below
os.environ["REPO"] = REPO
print("data dir:", DATA)
""")

add(BASH, """
set -e
cd /content
if [ ! -d MedAgentx ]; then git clone --depth 1 -b "$BRANCH" "$REPO" MedAgentx; fi
cd MedAgentx && git log --oneline -1
pip install -q sentence-transformers faiss-cpu structlog pydantic pydantic-settings httpx tiktoken \\
    statsmodels scipy scikit-learn datasets huggingface_hub pyarrow pillow torchxrayvision
""")

add(BASH, """
set -e
# Build llama.cpp's llama-server with CUDA for the T4 (compute capability 7.5), cached on Drive afterwards.
# The FlashAttention CUDA kernels are the slowest part to compile and are not needed here, so they are off.
# Output is streamed so you can see progress. Re-running resumes the build instead of restarting it.
if [ ! -x "$MEDX_DATA_DIR/llama/llama-server" ]; then
  [ -d /content/llama.cpp ] || git clone -q --depth 1 https://github.com/ggml-org/llama.cpp /content/llama.cpp
  cd /content/llama.cpp
  cmake -B build -DGGML_CUDA=ON -DGGML_CUDA_FA=OFF -DCMAKE_CUDA_ARCHITECTURES=75 -DLLAMA_CURL=OFF \\
        -DBUILD_SHARED_LIBS=OFF -DCMAKE_BUILD_TYPE=Release > /dev/null
  time cmake --build build --config Release -j "$(nproc)" --target llama-server
  mkdir -p "$MEDX_DATA_DIR/llama"
  cp build/bin/llama-server "$MEDX_DATA_DIR/llama/"
fi
"$MEDX_DATA_DIR/llama/llama-server" --version 2>&1 | head -n 3
""")
add(CODE, """
# Same model file as the laptop pilot (Qwen2.5-3B-Instruct, Q4_K_M). The hash must match exactly.
import hashlib
from huggingface_hub import hf_hub_download

EXPECTED_SHA256 = "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d"
MODEL = hf_hub_download("Qwen/Qwen2.5-3B-Instruct-GGUF", "qwen2.5-3b-instruct-q4_k_m.gguf",
                        local_dir=os.path.join(DATA, "models"))
h = hashlib.sha256()
with open(MODEL, "rb") as f:
    for block in iter(lambda: f.read(1 << 24), b""):
        h.update(block)
assert h.hexdigest() == EXPECTED_SHA256, f"model differs from the laptop pilot: {h.hexdigest()}"
print("model ok:", MODEL)
""")

add(BASH, """
set -e
cd /content/MedAgentx
# Benchmarks and the textbook corpus. Writes data/research/MANIFEST.json with revisions and row counts.
if [ ! -f "$MEDX_DATA_DIR/datasets/textbooks_train.jsonl" ]; then
  python scripts/research/download_data.py
fi
ls -la "$MEDX_DATA_DIR/datasets" | head -n 20
""")

add(BASH, """
set -e
cd /content/MedAgentx
# Embed all 125,847 passages on the GPU (resumable in shards). Roughly 5-10 minutes on a T4.
if [ ! -f "$MEDX_DATA_DIR/index/textbooks/vectors.faiss" ]; then
  python scripts/research/build_index.py 2>&1 | grep -v Warning | tail -n 5
fi
cat "$MEDX_DATA_DIR/index/textbooks/meta.json"
""")

add(CODE, """
import subprocess, time, urllib.request

def server_ok():
    try:
        return urllib.request.urlopen("http://127.0.0.1:8081/health", timeout=3).status == 200
    except Exception:
        return False

if not server_ok():
    log = open("/content/llama_server.log", "w")
    subprocess.Popen([os.path.join(DATA, "llama", "llama-server"), "-m", MODEL, "--port", "8081",
                      "-c", "8192", "-ngl", "99", "-np", "1"], stdout=log, stderr=log)
    for _ in range(90):
        if server_ok():
            break
        time.sleep(2)
assert server_ok(), "llama-server did not start; see /content/llama_server.log"
print("llama-server is up (GPU offload)")
""")

add(CODE, """
import json, subprocess, sys
os.chdir("/content/MedAgentx")
ACMR_PROBE = json.dumps({"force_rounds": 2})   # probe mode: always 2 rounds, so replay can derive any threshold

def run_eval(benchmark, split, n, systems):
    cmd = [sys.executable, "scripts/research/run_eval.py", "--benchmark", benchmark, "--split", split,
           "--n", str(n), "--systems", systems, "--out-dir", RUNS, "--acmr-config", ACMR_PROBE]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        if line.startswith(("item", "medqa", "pubmedqa", "medmcqa", "[error]", "time box")) or "Error" in line:
            print(line.rstrip())
    p.wait()
    print("exit code", p.returncode)
""")

add(MD, """
### Step 1: tune the ACMR thresholds on development questions only
These questions are drawn from the MedQA **training** file and never overlap with the test sample.
""")

add(CODE, """
run_eval("medqa", "dev", N_DEV, "acmr")
r = subprocess.run([sys.executable, "scripts/research/tune_acmr.py",
                    "--probe", os.path.join(RUNS, "medqa__dev__PROPOSED_MEDAGENTX.jsonl")],
                   capture_output=True, text=True)
print(r.stdout[-600:], r.stderr[-400:])
""")

add(MD, "### Step 2: test runs (all 8 systems per question; resumable)")
add(CODE, "run_eval('medqa', 'test', N_MEDQA, 'all')")
add(CODE, "run_eval('pubmedqa', 'test', N_PUBMEDQA, 'all')")
add(CODE, "run_eval('medmcqa', 'test', N_MEDMCQA, 'all')")

add(CODE, """
if RUN_IMAGING:
    from huggingface_hub import hf_hub_download
    hf_hub_download("g-ronimo/NIH-Chest-X-ray-dataset_resized300px", "data/test-00000-of-00004.parquet",
                    repo_type="dataset", local_dir=os.path.join(DATA, "datasets", "nih"))
    r = subprocess.run([sys.executable, "scripts/research/eval_imaging.py", "--limit", "3000"],
                       capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-300:])
else:
    print("imaging skipped (already evaluated on the laptop)")
""")

add(MD, "### Step 3: build the tables and package the results")
add(CODE, """
r = subprocess.run([sys.executable, "scripts/research/make_results.py", "--runs", RUNS],
                   capture_output=True, text=True)
print(r.stdout[-500:], r.stderr[-300:])

import glob, platform, shutil, zipfile
env = {
    "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip(),
    "python": platform.python_version(),
    "model_sha256": EXPECTED_SHA256,
    "llama_server": subprocess.run([os.path.join(DATA, "llama", "llama-server"), "--version"],
                                   capture_output=True, text=True).stderr.strip()[:300],
    "repo_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
    "n": {"medqa": N_MEDQA, "pubmedqa": N_PUBMEDQA, "medmcqa": N_MEDMCQA, "dev": N_DEV},
    "index_meta": json.load(open(os.path.join(DATA, "index", "textbooks", "meta.json"))),
}
json.dump(env, open("research/evaluation_results/environment.json", "w"), indent=2)

out = "/content/drive/MyDrive/medagentx_results.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for f in glob.glob(os.path.join(RUNS, "*.jsonl")):
        z.write(f, "runs/" + os.path.basename(f))
    for f in ["research/evaluation_results/summary.json", "research/evaluation_results/acmr_tuned.json",
              "research/evaluation_results/environment.json", "data/research/MANIFEST.json"]:
        if os.path.exists(f):
            z.write(f, os.path.basename(f))
    for f in glob.glob("paper/generated/*.tex"):
        z.write(f, "generated/" + os.path.basename(f))
print("saved", out, round(os.path.getsize(out) / 1e6, 1), "MB")
try:
    from google.colab import files
    files.download(out)
except Exception as e:
    print("download from Drive instead:", e)
""")


def build() -> dict:
    nb_cells = []
    for kind, src in cells:
        if kind == MD:
            nb_cells.append({"cell_type": "markdown", "metadata": {}, "source": src.splitlines(True)})
            continue
        body = ("%%bash\n" + src) if kind == BASH else src
        nb_cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                         "source": body.splitlines(True)})
    return {"cells": nb_cells,
            "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                         "kernelspec": {"display_name": "Python 3", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    for i, (kind, src) in enumerate(cells):
        if kind == CODE:
            ast.parse(src, filename=f"cell{i}")  # syntax check
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "medagentx_colab.ipynb")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(build(), f, indent=1)
    print("wrote", path, len(cells), "cells")
