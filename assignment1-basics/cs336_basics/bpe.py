import heapq
import json
import os
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from time import perf_counter
from typing import BinaryIO

import regex

PAT = regex.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
Pair = tuple[bytes, bytes]


@dataclass(slots=True)
class PairCount:
    count: int
    pair: Pair

    def __lt__(self, other: "PairCount") -> bool:
        # heapq is a min-heap; prefer larger counts and then larger byte pairs.
        return (self.count, self.pair) > (other.count, other.pair)


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_tokens: list[bytes],
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    if not file_size:
        return [0]
    markers = sorted(filter(None, split_special_tokens), key=len, reverse=True)
    if not markers or desired_num_chunks <= 1:
        return [0, file_size]

    pattern = regex.compile(b"|".join(regex.escape(marker) for marker in markers))
    overlap = len(markers[0]) - 1
    targets = iter(i * file_size // desired_num_chunks for i in range(1, desired_num_chunks))
    target = next(targets, None)
    boundaries = [0]
    offset = 0
    pending = b""

    while target is not None:
        block = file.read(64 * 1024)
        pending += block
        # Save any suffix where a marker could extend into the next block.
        scan_end = max(0, len(pending) - overlap) if block else len(pending)
        consumed = scan_end
        for match in pattern.finditer(pending):
            if match.start() >= scan_end:
                break
            consumed = max(consumed, match.end())
            boundary = offset + match.start()
            if boundary >= target:
                if boundary > boundaries[-1]:
                    boundaries.append(boundary)
                while target is not None and target <= boundary:
                    target = next(targets, None)
                if target is None:
                    break
        if not block:
            break
        pending = pending[consumed:]
        offset += consumed

    return [*boundaries, file_size]


def train_bpe(
    input_path: str | os.PathLike[str],
    vocab_size: int,
    special_tokens: list[str],
    *,
    phase_times: dict[str, float] | None = None,
) -> tuple[dict[int, bytes], list[Pair]]:
    byte_tokens = tuple(bytes([a]) for a in range(256))
    vocab = dict(enumerate(byte_tokens))
    for token in dict.fromkeys(special_tokens):
        vocab[len(vocab)] = token.encode("utf-8")

    markers = sorted(filter(None, special_tokens), key=len, reverse=True)
    special_pattern = regex.compile("|".join(regex.escape(marker) for marker in markers)) if markers else None
    token_counts = Counter()

    started = perf_counter()
    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, 32, [marker.encode("utf-8") for marker in markers])
        for start, end in pairwise(boundaries):
            f.seek(start)
            chunk = f.read(end - start).decode("utf-8")
            spans = special_pattern.splititer(chunk) if special_pattern else (chunk,)
            for span in spans:
                token_counts.update(match.group() for match in PAT.finditer(span))
    pretokenized_at = perf_counter()

    tokens = []
    frequencies = []
    pairs_to_token = defaultdict(set)
    pair_freqs = Counter()
    for token_id, (text, frequency) in enumerate(token_counts.items()):
        token = tuple(byte_tokens[value] for value in text.encode("utf-8"))
        tokens.append(token)
        frequencies.append(frequency)
        for pair in pairwise(token):
            pairs_to_token[pair].add(token_id)
            pair_freqs[pair] += frequency

    pair_freq_heap = [PairCount(count, pair) for pair, count in pair_freqs.items()]
    heapq.heapify(pair_freq_heap)
    indexed_at = perf_counter()

    merges = []
    while len(vocab) < vocab_size and pair_freq_heap:
        entry = heapq.heappop(pair_freq_heap)
        mfq_pair = entry.pair
        if pair_freqs[mfq_pair] != entry.count:
            continue  # A later update superseded this heap entry.

        pair_txt = mfq_pair[0] + mfq_pair[1]
        vocab[len(vocab)] = pair_txt
        merges.append(mfq_pair)
        changed_pairs = set()

        for token_id in tuple(pairs_to_token[mfq_pair]):
            token = tokens[token_id]
            frequency = frequencies[token_id]
            for pair in pairwise(token):
                pairs_to_token[pair].discard(token_id)
                pair_freqs[pair] -= frequency
                changed_pairs.add(pair)

            merged_token = []
            position = 0
            while position < len(token):
                if token[position : position + 2] == mfq_pair:
                    merged_token.append(pair_txt)
                    position += 2
                else:
                    merged_token.append(token[position])
                    position += 1

            tokens[token_id] = tuple(merged_token)
            for pair in pairwise(merged_token):
                pairs_to_token[pair].add(token_id)
                pair_freqs[pair] += frequency
                changed_pairs.add(pair)

        for pair in changed_pairs:
            if pair_freqs[pair]:
                heapq.heappush(pair_freq_heap, PairCount(pair_freqs[pair], pair))
            else:
                del pair_freqs[pair]
                del pairs_to_token[pair]

    if phase_times is not None:
        phase_times.update(
            pretokenization=pretokenized_at - started,
            pair_index=indexed_at - pretokenized_at,
            merges=perf_counter() - indexed_at,
        )
    return vocab, merges


def train_tinystories(
    input_path: str | os.PathLike[str] = "data/TinyStoriesV2-GPT4-train.txt",
    output_dir: str | os.PathLike[str] = "data/tinystories_bpe",
) -> dict[str, float | int | str | dict[str, float]]:
    return _train_and_save(input_path, output_dir, vocab_size=10_000)


def train_openwebtext(
    input_path: str | os.PathLike[str] = "data/owt_train.txt",
    output_dir: str | os.PathLike[str] = "data/openwebtext_bpe",
) -> dict[str, float | int | str | dict[str, float]]:
    """Train OpenWebText with a 32,000-token limit and save the vocabulary and merges as hex JSON."""
    return _train_and_save(input_path, output_dir, vocab_size=32_000)


def _train_and_save(
    input_path: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    *,
    vocab_size: int,
) -> dict[str, float | int | str | dict[str, float]]:
    from resource import RUSAGE_SELF, getrusage

    phase_times = {}
    started = perf_counter()
    vocab, merges = train_bpe(input_path, vocab_size, ["<|endoftext|>"], phase_times=phase_times)
    training_seconds = perf_counter() - started
    peak_rss = getrusage(RUSAGE_SELF).ru_maxrss
    peak_rss_bytes = peak_rss if sys.platform == "darwin" else peak_rss * 1024

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "vocab.json").open("w", encoding="utf-8") as file:
        json.dump({token_id: token.hex() for token_id, token in vocab.items()}, file, indent=2)
    with (destination / "merges.json").open("w", encoding="utf-8") as file:
        json.dump([[left.hex(), right.hex()] for left, right in merges], file, indent=2)

    longest_token = max(vocab.values(), key=len)
    return {
        "training_seconds": training_seconds,
        "peak_rss_bytes": peak_rss_bytes,
        "vocab_size": len(vocab),
        "merge_count": len(merges),
        "longest_token": longest_token.decode("utf-8", errors="backslashreplace"),
        "longest_token_bytes": len(longest_token),
        "phase_seconds": phase_times,
    }



class Tokenizer:
    def __init__(self, vocab, merges, special_tokens=None):
        self.vocab = vocab.copy()
        self.merge_ranks = {pair: rank for rank, pair in enumerate(merges)}
        self.special_tokens = special_tokens or ()
        self.token_ids = {token: token_id for token_id, token in vocab.items()}
        next_id = max(vocab, default=-1) + 1
        for marker in special_tokens or ():
            token = marker.encode("utf-8")
            if token not in self.token_ids:
                self.vocab[next_id] = token
                self.token_ids[token] = next_id
                next_id += 1

    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        with open(vocab_filepath, encoding="utf-8") as file:
            vocab = {int(token_id): bytes.fromhex(token) for token_id, token in json.load(file).items()}
        with open(merges_filepath, encoding="utf-8") as file:
            merges = [(bytes.fromhex(left), bytes.fromhex(right)) for left, right in json.load(file)]
        return cls(vocab, merges, special_tokens)

    def encode(self, text: str) -> list[int]:
        markers = sorted(filter(None, self.special_tokens), key=len, reverse=True)
        special_pattern = regex.compile("(" + "|".join(map(regex.escape, markers)) + ")") if markers else None

        out = []
        spans = special_pattern.splititer(text) if special_pattern else (text,)
        for index, span in enumerate(spans):
            if index % 2:
                out.append(self.token_ids[span.encode("utf-8")])
                continue

            for match in PAT.finditer(span):
                tokens = [bytes([byte]) for byte in match[0].encode("utf-8")]
                while len(tokens) > 1:
                    best_rank = float("inf")
                    for position, pair in enumerate(pairwise(tokens)):
                        rank = self.merge_ranks.get(pair, float("inf"))
                        if rank < best_rank:
                            best_rank, best_position = rank, position
                    if best_rank == float("inf"):
                        break
                    left, right = tokens[best_position : best_position + 2]
                    tokens[best_position : best_position + 2] = [left + right]
                out.extend(self.token_ids[token] for token in tokens)

        return out

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for text in iterable:
            yield from self.encode(text)

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[token_id] for token_id in ids).decode("utf-8", errors="replace")




