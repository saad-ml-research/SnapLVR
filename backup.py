"""Copy a checkpoint to a private Hugging Face repo.  Run `hf auth login` once first (token with write access).

  python backup.py /workspace/runs/nce_anchor/checkpoint-156
"""
import os, sys
from huggingface_hub import HfApi

path = os.path.abspath(sys.argv[1])
name = "snaplvr-" + os.path.basename(os.path.dirname(path)).replace("_", "-") + "-" + os.path.basename(path)
api = HfApi()
repo = f"{api.whoami()['name']}/{name}"
api.create_repo(repo, private=True, exist_ok=True)
assert api.repo_info(repo).private, f"{repo} already exists and is public; not uploading"
api.upload_folder(repo_id=repo, folder_path=path)
have = {s.rfilename: s.size for s in api.repo_info(repo, files_metadata=True).siblings}
bad = [f for f in os.listdir(path) if os.path.isfile(os.path.join(path, f)) and have.get(f) != os.path.getsize(os.path.join(path, f))]
print("PROBLEM, not uploaded correctly: " + ", ".join(bad) if bad else f"backed up (private): {repo}")
