"""Copy the app and the settings to a Hugging Face Space."""
import json
import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
cfg = json.loads((ROOT / "model_config.json").read_text())

api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo(cfg["space_repo"], repo_type="space", space_sdk="static", exist_ok=True)

with tempfile.TemporaryDirectory() as tmp:
    shutil.copytree(ROOT / "app", tmp, dirs_exist_ok=True)
    shutil.copy(ROOT / "model_config.json", Path(tmp) / "model_config.json")
    api.upload_folder(folder_path=tmp, repo_id=cfg["space_repo"], repo_type="space",
                      commit_message=f"Deploy {cfg['model_repo']}@{cfg['revision']}")

print(f"Deployed {cfg['revision']} to https://huggingface.co/spaces/{cfg['space_repo']}")
