from collections.abc import Iterable
from itertools import islice
from pathlib import Path
from random import Random

from fastwarc.warc import ArchiveIterator, WarcRecordType
from warcio.archiveiterator import ArchiveIterator as WARCReader

from cs336_data.extractor import (
    extract_text_from_html_bytes,
    gopher_quality_filter,
    identify_hate_speech,
    identify_language,
    identify_NSFW,
    mask_emails,
    mask_ips,
    mask_phone_numbers,
)
from cs336_data.filter_wet import filter_document

DATA_DIR = Path(__file__).resolve().parents[1] / "local-shared-data" / "CC"


def compare_extractions() -> None:
    wet_pages = []
    with (DATA_DIR / "example.warc.wet.gz").open("rb") as source:
        records = ArchiveIterator(source, record_types=WarcRecordType.conversion)
        for record in islice(records, 2):
            wet_pages.append((
                record.headers["WARC-Refers-To"],
                record.headers["WARC-Target-URI"],
                record.reader.read().decode("utf-8"),
            ))

    record_ids = {record_id for record_id, _, _ in wet_pages}
    warc_text = {}
    with (DATA_DIR / "example.warc.gz").open("rb") as source:
        for record in ArchiveIterator(source, record_types=WarcRecordType.response, auto_decode="all"):
            record_id = record.headers["WARC-Record-ID"]
            if record_id in record_ids:
                warc_text[record_id] = extract_text_from_html_bytes(record.reader.read())
                if len(warc_text) == 2:
                    break

    if len(warc_text) != 2:
        raise ValueError("Could not match the first two WET pages to WARC responses")

    extracted = "\n\n".join(f"=== {url} ===\n{warc_text[record_id]}" for record_id, url, _ in wet_pages)
    common_crawl = "\n\n".join(f"=== {url} ===\n{text}" for _, url, text in wet_pages)
    (DATA_DIR / "my_extraction.txt").write_text(extracted + "\n", encoding="utf-8")
    (DATA_DIR / "wet_extraction.txt").write_text(common_crawl + "\n", encoding="utf-8")


def sample_languages() -> Path:
    """Write 20 randomly sampled WARC pages for manual language review."""
    rng = Random(336)
    samples = []
    seen = 0
    with (DATA_DIR / "example.warc.gz").open("rb") as source:
        for record in ArchiveIterator(source, record_types=WarcRecordType.response, auto_decode="all"):
            content_type = record.http_headers.get("Content-Type", "") if record.http_headers else ""
            if content_type.split(";", 1)[0].strip().lower() != "text/html":
                continue

            # Reservoir sampling gives every HTML response an equal chance in one pass.
            seen += 1
            slot = seen - 1 if seen <= 20 else rng.randrange(seen)
            if slot >= 20:
                continue

            page = (record.headers["WARC-Target-URI"], record.reader.read())
            if seen <= 20:
                samples.append(page)
            else:
                samples[slot] = page

    if len(samples) < 20:
        raise ValueError(f"Found only {len(samples)} HTML responses in the WARC file")

    entries = []
    for index, (url, html) in enumerate(samples, start=1):
        text = extract_text_from_html_bytes(html)
        label, score = identify_language(" ".join(text.splitlines()))
        entries.append(
            f"=== Sample {index} ===\n"
            f"URL: {url}\n"
            "Your label: \n"
            f"fastText: {label.removeprefix('__label__')} ({score:.4f})\n\n"
            f"{text[:1500]}"
        )

    output_path = DATA_DIR / "language_samples.txt"
    output_path.write_text("\n\n".join(entries) + "\n", encoding="utf-8")
    return output_path


def _keep_random_sample[T](samples: list[T], item: T, seen: int, count: int, rng: Random) -> None:
    if len(samples) < count:
        samples.append(item)
    elif (slot := rng.randrange(seen)) < count:
        samples[slot] = item


def _sample[T](items: Iterable[T], count: int) -> list[T]:
    rng = Random(336)
    samples = []
    for seen, item in enumerate(items, start=1):
        _keep_random_sample(samples, item, seen, count, rng)
    if len(samples) != count:
        raise ValueError(f"Expected {count} samples, found only {len(samples)}")
    return samples


def sample_warc_reviews() -> tuple[Path, Path, Path]:
    """Write the PII, harmful-content, and Gopher reports from the sample WARC."""
    pages = []
    pii_pages = []
    page_rng = Random(336)
    pii_rng = Random(337)
    pages_seen = pii_seen = 0
    with (DATA_DIR / "example.warc.gz").open("rb") as source:
        for record in WARCReader(source):
            if record.rec_type != "response" or record.http_headers is None:
                continue
            content_type = record.http_headers.get_header("Content-Type") or ""
            if content_type.split(";", 1)[0].strip().lower() != "text/html":
                continue

            text = extract_text_from_html_bytes(record.content_stream().read()).strip()
            if not text:
                continue
            url = record.rec_headers.get_header("WARC-Target-URI")
            pages_seen += 1
            _keep_random_sample(pages, (url, text), pages_seen, 20, page_rng)

            masked, emails = mask_emails(text)
            masked, phones = mask_phone_numbers(masked)
            masked, ips = mask_ips(masked)
            if emails + phones + ips:
                pii_seen += 1
                sample = (url, text, masked, emails, phones, ips)
                _keep_random_sample(pii_pages, sample, pii_seen, 20, pii_rng)

    if len(pages) < 20 or len(pii_pages) < 20:
        raise ValueError(f"Found only {pages_seen} pages and {pii_seen} pages with PII replacements")

    pii_path = DATA_DIR / "pii_samples.txt"
    with pii_path.open("w", encoding="utf-8") as output:
        for index, (url, text, masked, emails, phones, ips) in enumerate(pii_pages, start=1):
            output.write(
                f"=== Sample {index} ===\nURL: {url}\n"
                f"Replacements: {emails} email, {phones} phone, {ips} IP\n"
                f"\nBefore:\n{text}\n\nAfter:\n{masked}\n\n"
            )

    harmful_path = DATA_DIR / "harmful_samples.txt"
    gopher_path = DATA_DIR / "gopher_samples.txt"
    harmful_count = gopher_count = 0
    with harmful_path.open("w", encoding="utf-8") as harmful, gopher_path.open("w", encoding="utf-8") as gopher:
        for index, (url, text) in enumerate(pages, start=1):
            one_line = " ".join(text.splitlines())
            nsfw_label, nsfw_score = identify_NSFW(one_line)
            toxic_label, toxic_score = identify_hate_speech(one_line)
            harmful_count += nsfw_label == "__label__nsfw" or toxic_label == "__label__toxic"
            gopher_kept = gopher_quality_filter(text)
            gopher_count += gopher_kept

            heading = f"=== Sample {index} ===\nURL: {url}\n"
            excerpt = text[:2000]
            if len(text) > len(excerpt):
                excerpt += "\n[Excerpt truncated]"
            harmful.write(
                heading + f"NSFW: {nsfw_label.removeprefix('__label__')} ({nsfw_score:.4f})\n"
                f"Toxicity: {toxic_label.removeprefix('__label__')} ({toxic_score:.4f})\n"
                f"Your judgment:\n\n{excerpt}\n\n"
            )
            decision = "keep" if gopher_kept else "discard"
            gopher.write(heading + f"Gopher: {decision}\nYour judgment:\n\n{excerpt}\n\n")
        harmful.write(f"Predicted harmful: {harmful_count}/{len(pages)}\n")
        gopher.write(f"Passed Gopher: {gopher_count}/{len(pages)}\n")
    return pii_path, harmful_path, gopher_path


def _rejected_wet_pages(wet_path: Path) -> Iterable[tuple[str, str, str]]:
    with wet_path.open("rb") as source:
        for record in ArchiveIterator(source, record_types=WarcRecordType.conversion):
            text = record.reader.read().decode("utf-8", errors="replace")
            rejected_by, _ = filter_document(text)
            if rejected_by is not None:
                yield record.headers["WARC-Target-URI"], rejected_by, text[:2000]


def sample_filtered() -> Path:
    """Review five retained and five rejected pages from the local WET run."""
    with (DATA_DIR.parent / "filtered_wet.txt").open(encoding="utf-8") as corpus:
        kept = _sample((line.rstrip("\n")[:2000] for line in corpus), 5)
    rejected = _sample(_rejected_wet_pages(DATA_DIR / "example.warc.wet.gz"), 5)

    output_path = DATA_DIR / "filtered_samples.txt"
    with output_path.open("w", encoding="utf-8") as output:
        for index, text in enumerate(kept, start=1):
            output.write(f"=== Retained {index} ===\n{text}\n\n")
        for index, (url, stage, text) in enumerate(rejected, start=1):
            output.write(f"=== Rejected {index} ===\nURL: {url}\nRemoved by: {stage}\n\n{text}\n\n")
    return output_path


def tokenize_filtered() -> int:
    """Write GPT-2 token IDs as uint16, with an end-of-text token after each document."""
    import numpy as np
    from transformers import AutoTokenizer, GPT2TokenizerFast

    assets = DATA_DIR.parent
    local_tokenizer = assets / "gpt2-tokenizer.json"
    if local_tokenizer.is_file():
        tokenizer = GPT2TokenizerFast(tokenizer_file=str(local_tokenizer))
    else:
        tokenizer = AutoTokenizer.from_pretrained("gpt2")

    token_count = 0
    with (assets / "filtered_wet.txt").open(encoding="utf-8") as corpus, (assets / "filtered_wet.bin").open("wb") as output:
        for line in corpus:
            ids = tokenizer.encode(line.rstrip("\n"), add_special_tokens=False, verbose=False)
            ids.append(tokenizer.eos_token_id)
            np.asarray(ids, dtype=np.uint16).tofile(output)
            token_count += len(ids)
    (assets / "token_count.txt").write_text(f"{token_count}\n", encoding="utf-8")
    return token_count


if __name__ == "__main__":
    if not all((DATA_DIR / name).is_file() for name in ("my_extraction.txt", "wet_extraction.txt")):
        compare_extractions()
    if not (DATA_DIR / "language_samples.txt").is_file():
        sample_languages()
    for report in sample_warc_reviews():
        print(report)
    print(sample_filtered())
    print(f"GPT-2 token count: {tokenize_filtered():,}")
