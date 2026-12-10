from __future__ import annotations

import os
from typing import Any

from cs336_data.extractor import (
    extract_text_from_html_bytes,
    gopher_quality_filter,
    identify_hate_speech,
    identify_language,
    identify_NSFW,
    identify_quality_filter,
    line_dedup,
    mask_emails,
    mask_ips,
    mask_phone_numbers,
    minhash_dedup,
)


def run_extract_text_from_html_bytes(html_bytes: bytes) -> str | None:
    return extract_text_from_html_bytes(html_bytes)


def run_identify_language(text: str) -> tuple[Any, float]:
    # fastText predicts one line at a time.
    label, score = identify_language(" ".join(text.splitlines()))
    return label.removeprefix("__label__"), float(score)


def run_mask_emails(text: str) -> tuple[str, int]:
    return mask_emails(text)


def run_mask_phone_numbers(text: str) -> tuple[str, int]:
    return mask_phone_numbers(text)


def run_mask_ips(text: str) -> tuple[str, int]:
    return mask_ips(text)


def run_classify_nsfw(text: str) -> tuple[Any, float]:
    label, score = identify_NSFW(" ".join(text.splitlines()))
    return label.removeprefix("__label__"), float(score)


def run_classify_toxic_speech(text: str) -> tuple[Any, float]:
    label, score = identify_hate_speech(" ".join(text.splitlines()))
    return label.removeprefix("__label__"), float(score)


def run_classify_quality(text: str) -> tuple[Any, float]:
    label, score = identify_quality_filter(" ".join(text.splitlines()))
    return {"__label__0": "cc", "__label__1": "wiki"}[label], float(score)


def run_gopher_quality_filter(text: str) -> bool:
    return gopher_quality_filter(text)


def run_exact_line_deduplication(
    input_files: list[os.PathLike], output_directory: os.PathLike
):
    line_dedup([os.fsdecode(path) for path in input_files], os.fsdecode(output_directory))


def run_minhash_deduplication(
    input_files: list[os.PathLike],
    num_hashes: int,
    num_bands: int,
    ngrams: int,
    jaccard_threshold: float,
    output_directory: os.PathLike,
):
    minhash_dedup(
        in_files=[os.fsdecode(path) for path in input_files],
        num_hashes=num_hashes,
        num_bands=num_bands,
        n_gram_length=ngrams,
        out_dir=os.fsdecode(output_directory),
        jaccard_threshold=jaccard_threshold,
    )
