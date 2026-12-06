"""Find and fetch LoRA files: an HF repo the user names, or an upload."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

# Filename markers of adapters that are not for the Wan 2.2 5B transformer.
# A heuristic on the *name* only; the UI says so.
_INCOMPATIBLE = re.compile(
    r"14b|flf2v|vace|animate|s2v|high[-_ ]?noise|low[-_ ]?noise|wan[-_ ]?2[._]?1",
    re.IGNORECASE,
)

_cache: dict[str, list[str]] = {}


class LoraError(RuntimeError):
    pass


@dataclass(frozen=True)
class LoraRef:
    """Either `repo` + `file` on the Hub, or `upload` (a local path). Not both."""

    repo: str = ""
    file: str = ""
    upload: str = ""

    @property
    def empty(self) -> bool:
        return not self.upload.strip() and not (self.repo.strip() and self.file.strip())


def _looks_compatible(filename: str) -> bool:
    if not filename.lower().endswith(".safetensors"):
        return False
    return _INCOMPATIBLE.search(Path(filename).name) is None


def _token() -> str | None:
    return os.environ.get("HF_TOKEN") or None


def _hub_error(repo: str, exc: Exception) -> LoraError:
    name = type(exc).__name__
    if name in {"RepositoryNotFoundError", "GatedRepoError"} or "401" in str(exc) or "403" in str(exc):
        return LoraError(
            f"Cannot read '{repo}': it does not exist, is private, or is gated. "
            "If it is gated or private, set HF_TOKEN to a token with access and restart."
        )
    if name in {"EntryNotFoundError", "RemoteEntryNotFoundError"}:
        return LoraError(f"That file is not in '{repo}'. Refresh the list and pick again.")
    return LoraError(f"Hugging Face request for '{repo}' failed: {name}: {exc}")


def list_files(repo: str, refresh: bool = False, include_incompatible: bool = False) -> list[str]:
    repo = repo.strip()
    if not repo:
        return []
    if refresh or repo not in _cache:
        from huggingface_hub import list_repo_files

        try:
            names = list_repo_files(repo, token=_token())
        except Exception as exc:  # noqa: BLE001 - mapped to a readable message, original chained
            raise _hub_error(repo, exc) from exc
        _cache[repo] = sorted(n for n in names if n.lower().endswith(".safetensors"))
    files = _cache[repo]
    return list(files) if include_incompatible else [n for n in files if _looks_compatible(n)]


def resolve(ref: LoraRef) -> Path:
    if ref.upload.strip():
        path = Path(ref.upload)
        if not path.is_file():
            raise LoraError(f"Uploaded LoRA is gone from disk: {path}")
        if path.suffix.lower() != ".safetensors":
            raise LoraError("Only .safetensors LoRA files are accepted.")
        return path
    repo, file = ref.repo.strip(), ref.file.strip()
    if not repo or not file:
        raise LoraError("A LoRA needs both a repo id and a file name.")
    if not file.lower().endswith(".safetensors"):
        raise LoraError("Only .safetensors LoRA files are accepted.")
    from huggingface_hub import hf_hub_download

    try:
        return Path(hf_hub_download(repo, file, token=_token()))
    except Exception as exc:  # noqa: BLE001
        raise _hub_error(repo, exc) from exc
