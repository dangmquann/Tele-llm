import os
import json
import random
from typing import Optional, Dict, List, Union

from datasets import load_dataset, Dataset, DatasetDict, concatenate_datasets
from loguru import logger

try:
    from huggingface_hub import hf_hub_download
except Exception:  # optional dependency
    hf_hub_download = None  # type: ignore


SUBSETS = ["arxiv", "standard", "web", "wiki"]


def _subset_to_local_path(root_path: str, subset: str) -> str:
    filename = f"{subset}.jsonl"
    return os.path.join(root_path, subset, filename)


def _resolve_file(
    root_path: str,
    subset: str,
    repo_id: Optional[str] = None,
    repo_subdir: Optional[str] = None,
) -> Optional[str]:
    local_path = _subset_to_local_path(root_path, subset)
    if os.path.exists(local_path) and os.path.getsize(local_path) > 0:
        logger.info(f"Loading local file: {local_path}")
        return local_path

    if repo_id and hf_hub_download is not None:
        try:
            subdir = repo_subdir or ""
            repo_path = f"{subdir}/{subset}/{subset}.jsonl" if subdir else f"{subset}/{subset}.jsonl"
            downloaded = hf_hub_download(repo_id=repo_id, filename=repo_path)
            return downloaded
        except Exception:
            return None

    return None


def _load_single_subset(path: str, streaming: bool = False) -> Dataset:
    return load_dataset(
        "json",
        data_files={"train": path},
        split="train",
        streaming=streaming,
    )


def load_tele_data(
    root_path: str,
    subset: str = "full",
    streaming: bool = False,
    repo_id: Optional[str] = None,
    repo_subdir: Optional[str] = None,
) -> Union[Dataset, DatasetDict]:
    subset = subset.lower()
    if subset != "full" and subset not in SUBSETS:
        raise ValueError(f"Unknown subset '{subset}'. Valid: {SUBSETS + ['full']}")

    if subset == "full":
        datasets_list: List[Dataset] = []
        for name in SUBSETS:
            file_path = _resolve_file(root_path, name, repo_id=repo_id, repo_subdir=repo_subdir)
            if not file_path:
                continue
            ds = _load_single_subset(file_path, streaming=streaming)
            if len(ds) == 0 and not streaming:
                continue
            datasets_list.append(ds)

        if not datasets_list:
            raise FileNotFoundError("No subset files found or all are empty.")

        if streaming:
            # Streaming datasets cannot be concatenated directly; return dict
            return DatasetDict({name: _load_single_subset(_resolve_file(root_path, name, repo_id, repo_subdir), streaming=True)
                                for name in SUBSETS if _resolve_file(root_path, name, repo_id, repo_subdir)})

        merged = concatenate_datasets(datasets_list)
        return merged

    # single subset
    file_path = _resolve_file(root_path, subset, repo_id=repo_id, repo_subdir=repo_subdir)
    if not file_path:
        raise FileNotFoundError(f"Subset file for '{subset}' not found.")
    return _load_single_subset(file_path, streaming=streaming)


def preview_tele_data(
    root_path: str,
    subset: str = "wiki",
    n: int = 3,
    random_sample: bool = False,
    contains: Optional[str] = None,
    content_len: int = 600,
    repo_id: Optional[str] = None,
    repo_subdir: Optional[str] = None,
) -> None:
    ds = load_tele_data(root_path, subset=subset, streaming=False, repo_id=repo_id, repo_subdir=repo_subdir)

    records: List[Dict] = []
    for i in range(min(len(ds), 200000)):
        rec = ds[i]
        if contains:
            if contains.lower() not in str(rec.get("content", "")).lower():
                continue
        records.append(rec)
        if len(records) >= 50000:
            break

    if not records:
        print("No records matched.")
        return

    idxs = list(range(len(records)))
    if random_sample:
        random.shuffle(idxs)
    idxs = idxs[:n]

    for k, i in enumerate(idxs, 1):
        rec = records[i]
        rid = rec.get("id")
        cat = rec.get("category")
        content = rec.get("content")
        print("=" * 80)
        print(f"[{k}] id={rid} | category={cat}")

        md = rec.get("metadata")
        if isinstance(md, str):
            try:
                md = json.loads(md)
            except Exception:
                md = {"metadata": md}
        elif not isinstance(md, dict):
            md = {"metadata": md}

        title = md.get("title") if isinstance(md, dict) else None
        url = md.get("url") if isinstance(md, dict) else None
        if title is not None:
            print(f"title: {title}")
        if url is not None:
            print(f"url: {url}")
        print("-" * 80)
        text = str(content) if content is not None else ""
        print(text if len(text) <= content_len else text[:content_len] + "...")
    print("=" * 80)


def _build_argparser():
    import argparse

    ap = argparse.ArgumentParser(description="Tele-Data JSONL loader and preview")
    ap.add_argument("root", help="Root directory containing subset folders (e.g., Tele-Data)")
    ap.add_argument("--subset", default="wiki", choices=SUBSETS + ["full"], help="Subset to load/preview")
    ap.add_argument("--n", type=int, default=3, help="Number of samples to show")
    ap.add_argument("--random", action="store_true", help="Random sampling instead of head")
    ap.add_argument("--contains", type=str, default=None, help="Filter keyword in content (case-insensitive)")
    ap.add_argument("--content-len", type=int, default=600, help="Max chars of content to print")
    ap.add_argument("--repo-id", type=str, default=None, help="HF repo id if loading via hub (optional)")
    ap.add_argument("--repo-subdir", type=str, default=None, help="Subdir inside repo where Tele-Data lives (optional)")
    return ap


def main():
    ap = _build_argparser()
    args = ap.parse_args()
    preview_tele_data(
        root_path=args.root,
        subset=args.subset,
        n=args.n,
        random_sample=args.random,
        contains=args.contains,
        content_len=args.content_len,
        repo_id=args.repo_id,
        repo_subdir=args.repo_subdir,
    )


if __name__ == "__main__":
    main()


