import os
from pathlib import Path


def download_checkpoint() -> Path:
    """Download the released weights (3.9 GB) into the Hugging Face cache."""
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    # huggingface_hub leaves a tqdm type argument of an overload unannotated.
    from huggingface_hub import hf_hub_download  # pyright: ignore[reportUnknownVariableType]

    return Path(
        hf_hub_download(
            "facebook/cowtracker2", "cowtracker2.safetensors", revision="ba58b873b63bee1ef8193b691232389fb743c4ba"
        )
    )
