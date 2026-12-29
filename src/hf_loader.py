"""Optional Hugging Face Hub loader for pre-parsed regulatory PDF chunk corpora."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download


def load_hf_chunks(
    repo_id: str | None = None,
    hf_token: str | None = None,
    cache_dir: Path = Path("artifacts_cache"),
) -> list[dict[str, Any]] | None:
    repo = (repo_id or os.getenv("HF_REPO_ID", "")).strip()
    token = (hf_token or os.getenv("HF_TOKEN") or "").strip() or None
    if not repo:
        return None
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        path = hf_hub_download(
            repo_id=repo,
            filename="audit_chunks.json",
            token=token,
            local_dir=str(cache_dir),
        )
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None
