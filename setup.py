"""
setup.py — Downloads the quantized GGUF model from HuggingFace Hub.

Run this once before grading or running inference:
    python setup.py

The grader calls this before importing inference.py, so inference.py
itself remains 100% network-free (passes AST scan).
"""
import os
from huggingface_hub import hf_hub_download

HF_REPO    = "baldeagle32/pocket-agent-model"
GGUF_FILE  = "model-Q3_K_M.gguf"
LOCAL_DIR  = "./quantized_model"

def download_model():
    os.makedirs(LOCAL_DIR, exist_ok=True)
    dest = os.path.join(LOCAL_DIR, GGUF_FILE)

    if os.path.exists(dest):
        size_mb = os.path.getsize(dest) / 1e6
        print(f"✅ Model already on disk: {dest} ({size_mb:.1f} MB) — skipping download.")
        return dest

    print(f"Downloading {GGUF_FILE} from {HF_REPO} ...")
    path = hf_hub_download(
        repo_id=HF_REPO,
        filename=GGUF_FILE,
        local_dir=LOCAL_DIR,
    )
    size_mb = os.path.getsize(path) / 1e6
    print(f"✅ Model saved to {path} ({size_mb:.1f} MB)")
    return path

if __name__ == "__main__":
    download_model()