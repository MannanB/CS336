import argparse
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from fastwarc.warc import ArchiveIterator, WarcRecordType

from cs336_data.extractor import (
    gopher_quality_filter,
    identify_hate_speech,
    identify_language,
    identify_NSFW,
    mask_emails,
    mask_ips,
    mask_phone_numbers,
)

FILTER_STAGES = ("English", "Gopher", "NSFW", "Toxic speech")


def filter_document(text: str) -> tuple[str | None, str]:
    """Return the first rejecting filter, or the training text if all filters pass."""
    text = text.strip()
    if not text:
        return "English", ""

    one_line = " ".join(text.split())
    language, score = identify_language(one_line)
    if language != "__label__en" or score < 0.7:
        return "English", ""
    if not gopher_quality_filter(text):
        return "Gopher", ""
    if identify_NSFW(one_line)[0] == "__label__nsfw":
        return "NSFW", ""
    if identify_hate_speech(one_line)[0] == "__label__toxic":
        return "Toxic speech", ""

    one_line, _ = mask_emails(one_line)
    one_line, _ = mask_phone_numbers(one_line)
    one_line, _ = mask_ips(one_line)
    return None, one_line


def filter_file(wet_path: Path, output_path: Path) -> Counter[str]:
    counts = Counter()
    with wet_path.open("rb") as source, output_path.open("w", encoding="utf-8") as output:
        for record in ArchiveIterator(source, record_types=WarcRecordType.conversion):
            counts["input"] += 1
            text = record.reader.read().decode("utf-8", errors="replace")
            rejected_by, filtered = filter_document(text)
            if rejected_by is None:
                output.write(filtered + "\n")
            else:
                counts[rejected_by] += 1

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter Common Crawl WET text into one document per line.")
    parser.add_argument("inputs", nargs="*", type=Path, help="WET files or directories containing *.wet.gz")
    parser.add_argument("--output", type=Path, default=Path("local-shared-data/filtered_wet.txt"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--raw-shards", type=int, help="Number of raw WET shards represented by the inputs")
    args = parser.parse_args()
    if args.workers < 1 or (args.raw_shards is not None and args.raw_shards < 1):
        parser.error("--workers and --raw-shards must be positive")

    shared = Path("/shared-data/english-wet-data")
    local = Path("local-shared-data/english-wet-data")
    example = Path("local-shared-data/CC/example.warc.wet.gz")
    inputs = args.inputs or [next((path for path in (local, shared) if path.is_dir()), example)]
    wet_paths = set()
    for path in inputs:
        if path.is_file():
            wet_paths.add(path.resolve())
        elif path.is_dir():
            wet_paths.update(file.resolve() for file in path.rglob("*.wet.gz") if file.is_file())
        else:
            parser.error(f"Input does not exist: {path}")
    if not wet_paths:
        parser.error("No WET files found")
    if args.output.resolve() in wet_paths:
        parser.error("Output must be separate from the input files")

    workers = min(args.workers, len(wet_paths))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    counts = Counter()
    with TemporaryDirectory(dir=args.output.parent) as directory:
        temp_dir = Path(directory)
        parts = [temp_dir / f"{index}.txt" for index in range(len(wet_paths))]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for part_counts in pool.map(filter_file, sorted(wet_paths), parts):
                counts.update(part_counts)

        combined = temp_dir / "combined.txt"
        with combined.open("wb") as output:
            for part in parts:
                with part.open("rb") as source:
                    shutil.copyfileobj(source, output)
                part.unlink()
        combined.replace(args.output)
    elapsed = perf_counter() - start

    discarded = sum(counts[stage] for stage in FILTER_STAGES)
    kept = counts["input"]
    print(f"Input: {kept:,} documents from {len(wet_paths):,} WET files")
    print(f"{'Filter':<15} {'Kept':>12} {'Dropped':>12} {'Share of all drops':>19}")
    for stage in FILTER_STAGES:
        dropped = counts[stage]
        kept -= dropped
        share = dropped / discarded if discarded else 0
        print(f"{stage:<15} {kept:>12,} {dropped:>12,} {share:>18.2%}")
    print(f"Wrote {kept:,} documents to {args.output}")
    print(f"Runtime: {elapsed:.2f}s with {workers} worker(s)")

    if args.raw_shards is not None:
        # 100,000 WET shards.
        hours = elapsed * 100_000 / args.raw_shards / 3600
        print(f"Estimated full April 2026 crawl: {hours:,.1f} hours at the same throughput, excluding downloads")


if __name__ == "__main__":
    main()
