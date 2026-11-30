"""Download Qwen models and PAWS into Hugging Face cache on a CPU/staging node."""
import argparse
from huggingface_hub import snapshot_download


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-0.8B"])
    args = p.parse_args()
    for model in args.models:
        print("Fetching", model, flush=True)
        snapshot_download(repo_id=model, repo_type="model")
    # PAWS is downloaded when prepare_data.py calls src.dataset.load_paws.


if __name__ == "__main__":
    main()
