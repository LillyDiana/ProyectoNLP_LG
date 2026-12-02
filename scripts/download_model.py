import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "hf_cache"))
from huggingface_hub import snapshot_download

MODEL_ID = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
LOCAL_DIR = str(ROOT / "models" / "llama-3.1-8b-instruct-4bit")

path = snapshot_download(repo_id=MODEL_ID, local_dir=LOCAL_DIR)
print("Downloaded to:", path)
