import os
import sys

from huggingface_hub import HfApi

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SPACE_FILES = [
    "README.md",
    "app.py",
    "requirements.txt",
    "dog_breed_model_efficientnet.h5",
    "class_names.json",
    "breed_descriptions_simple.csv",
]


def main():
    if len(sys.argv) != 2 or "/" not in sys.argv[1]:
        print(__doc__)
        sys.exit(1)
    repo_id = sys.argv[1]

    missing = [f for f in SPACE_FILES if not os.path.isfile(os.path.join(REPO_ROOT, f))]
    if missing:
        sys.exit(f"Missing files: {', '.join(missing)}")

    model_size = os.path.getsize(os.path.join(REPO_ROOT, "dog_breed_model_efficientnet.h5"))
    if model_size < 1_000_000:
        sys.exit(
            "dog_breed_model_efficientnet.h5 is only a Git LFS pointer. "
            "Run `git lfs install` and `git lfs pull` first."
        )

    api = HfApi()
    api.create_repo(repo_id, repo_type="space", space_sdk="gradio", exist_ok=True)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="space",
        folder_path=REPO_ROOT,
        allow_patterns=SPACE_FILES,
        commit_message="Deploy from GitHub repository",
    )
    print(f"Done: https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    main()
