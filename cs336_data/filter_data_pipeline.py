"""Filter English WET shards in parallel and deduplicate retained documents across all shards."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import fcntl
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from fastwarc.warc import ArchiveIterator, WarcRecordType

from cs336_data.data_preparation import normalize_text
from cs336_data.exact_deduplication import exact_deduplication
from cs336_data.minhash_deduplication import minhash_lsh_deduplicate
from cs336_data.gopher_quality_filters import gopher_quality_filter
from cs336_data.harmful_content import classify_nsfw, classify_toxic_speech
from cs336_data.mask_pii import mask_emails, mask_phone_numbers, mask_ips
from cs336_data.quality_classify import classify_quality

DATA = Path(__file__).resolve().parents[1] / "local-shared-data"
CHAPTER4 = DATA / "chapter4-1of20"


@dataclass(frozen=True)
class FilterConfig:
    # 所有 worker 共用的只读过滤配置
    nsfw_model_path: Path = DATA / "classifiers/dolma_fasttext_nsfw_jigsaw_model.bin"
    pii_model_path: Path | None = None
    quality_threshold: float = 0.9
    nsfw_threshold: float = 0.9
    toxic_threshold: float = 0.9


@dataclass
class ShardStats:
    shard_name: str
    n_input: int = 0
    n_kept: int = 0
    rejected_by_reason: Counter[str] = field(default_factory=Counter)
    n_pii_modified: int = 0
    elapsed_seconds: float = 0.0


def filter_document(text: str, config: FilterConfig, stats: ShardStats) -> str | None:
    # 返回保留的正文；丢弃时给首个拒绝原因加一，并返回 None。
    if not gopher_quality_filter(text):
        stats.rejected_by_reason["gopher_quality_filter"] += 1
        return None
    try:
        quality_label, quality_confidence = classify_quality(text)
    except ValueError:
        if normalize_text(text):
            raise
        stats.rejected_by_reason["empty_after_normalization"] += 1
        return None
    if quality_label == "cc" and quality_confidence > config.quality_threshold:
        stats.rejected_by_reason["quality_classify"] += 1
        return None
    nsfw_label, nsfw_confidence = classify_nsfw(text)
    if nsfw_label == "nsfw" and nsfw_confidence > config.nsfw_threshold:
        stats.rejected_by_reason["classify_nsfw"] += 1
        return None
    toxic_label, toxic_confidence = classify_toxic_speech(text)
    if toxic_label == "toxic" and toxic_confidence > config.toxic_threshold:
        stats.rejected_by_reason["classify_toxic_speech"] += 1
        return None
    masked_emails, n_emails = mask_emails(text)
    masked_phones, n_phones = mask_phone_numbers(masked_emails)
    masked_ips, n_ips = mask_ips(masked_phones)
    if n_emails + n_phones + n_ips > 0:
        stats.n_pii_modified += 1
    return masked_ips


def process_wet_shard(input_path: Path, output_path: Path, config: FilterConfig) -> ShardStats:
    # 一个 worker 流式处理一个分片，成功后发布 JSONL 并返回本片统计
    started = perf_counter()
    stats = ShardStats(input_path.name)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_path.parent) as staging_dir:
        temporary = Path(staging_dir) / output_path.name
        with input_path.open("rb") as source, temporary.open("w", encoding="utf-8") as output:
            for record in ArchiveIterator(source, record_types=WarcRecordType.conversion):
                stats.n_input += 1
                text = record.reader.read().decode("utf-8", errors="replace")
                filtered = filter_document(text, config, stats)
                if filtered is None:
                    continue
                row = {
                    "doc_id": record.headers["WARC-Record-ID"],
                    "url": record.headers["WARC-Target-URI"],
                    "shard": input_path.name,
                    "text": filtered,
                }
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                stats.n_kept += 1
        if stats.n_input != stats.n_kept + stats.rejected_by_reason.total():
            raise ValueError(f"{input_path.name}: Input document count must equal the sum of retained and rejected documents")
        temporary.replace(output_path)
    stats.elapsed_seconds = perf_counter() - started
    return stats


def filter_shards(inputs: list[Path], output_dir: Path, config: FilterConfig, workers: int) -> list[ShardStats]:
    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {}
        for path in inputs:
            output_path = output_dir / (path.name.removesuffix(".warc.wet.gz") + ".jsonl")
            future = pool.submit(process_wet_shard, path, output_path, config)
            futures[future] = path
        for future in as_completed(futures):
            try:
                stats = future.result()
            except Exception as error:
                for pending in futures:
                    pending.cancel()
                error.add_note(f"Failed to process shard: {futures[future]}")
                raise
            results.append(stats)
            print(f"[{stats.shard_name}] Kept {stats.n_kept:,}/{stats.n_input:,} documents "
                  f"in {stats.elapsed_seconds:.1f}s", flush=True)

    return sorted(results, key=lambda s: s.shard_name)


def read_filtered_rows(shard_paths: list[Path]):
    for path in shard_paths:
        with path.open(encoding="utf-8") as source:
            for line in source:
                yield json.loads(line)


def line_count(text: str) -> int:
    return text.count("\n") + int(bool(text) and not text.endswith("\n"))


def deduplicate_shards(shard_paths: list[Path], work_dir: Path, final_path: Path) -> dict:
    """按稳定的分片和行顺序编号，每篇一个临时文件，对接第 3 章的两个函数。"""
    started = perf_counter()
    docs_dir = work_dir / "docs"
    exact_dir = work_dir / "exact"
    fuzzy_dir = work_dir / "minhash"
    docs_dir.mkdir()
    docs = []
    input_lines = 0
    for index, row in enumerate(read_filtered_rows(shard_paths)):
        path = docs_dir / f"{index}.txt"
        # 与第 3 章 open(..., newline=None) 的行边界一致。
        text = row["text"].replace("\r\n", "\n").replace("\r", "\n")
        path.write_text(text, encoding="utf-8")
        input_lines += line_count(text)
        docs.append(path)

    exact_deduplication(docs, exact_dir)
    nonempty = []
    surviving_lines = 0
    for path in docs:
        exact_path = exact_dir / path.name
        text = exact_path.read_text(encoding="utf-8")
        surviving_lines += line_count(text)
        if text.strip():
            nonempty.append(exact_path)
    exact_finished = perf_counter()

    minhash_params = dict(num_hashes=64, num_bands=8, ngrams=5, jaccard_threshold=0.8)
    minhash_lsh_deduplicate(nonempty, output_directory=fuzzy_dir, **minhash_params)
    fuzzy_finished = perf_counter()

    # 只替换正文，保留代表文档的 doc_id、URL、分片和顺序。
    final_count = 0
    with final_path.open("w", encoding="utf-8") as output:
        for row, path in zip(read_filtered_rows(shard_paths), docs, strict=True):
            retained = fuzzy_dir / path.name
            if retained.is_file():
                row["text"] = retained.read_text(encoding="utf-8")
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                final_count += 1

    return {
        "input_documents": len(docs),
        "input_lines": input_lines,
        "exact_removed_lines": input_lines - surviving_lines,
        "exact_empty_documents": len(docs) - len(nonempty),
        "after_exact_documents": len(nonempty),
        "minhash_removed_documents": len(nonempty) - final_count,
        "final_documents": final_count,
        "minhash_params": minhash_params,
        "exact_seconds": exact_finished - started,
        "minhash_seconds": fuzzy_finished - exact_finished,
        "write_final_seconds": perf_counter() - fuzzy_finished,
    }


def run_filter_data_pipeline(
    inputs: list[Path], output_dir: Path, config: FilterConfig, workers: int = 4,
) -> list[ShardStats]:
    if not inputs or workers < 1:
        raise ValueError("Provide at least one input shard and a positive worker count")
    names = [path.name.removesuffix(".warc.wet.gz") + ".jsonl" for path in inputs]
    if len(set(names)) != len(inputs):
        raise ValueError("Input shard filenames must be unique")

    started = perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as staging_dir:
        staging = Path(staging_dir)
        results = filter_shards(inputs, staging, config, workers)
        filter_seconds = perf_counter() - started
        shard_paths = [staging / name for name in sorted(names)]
        with TemporaryDirectory(dir=staging) as work:
            final_path = staging / "corpus.tmp"
            dedup = deduplicate_shards(shard_paths, Path(work), final_path)

        n_input = sum(s.n_input for s in results)
        if dedup["input_documents"] != sum(s.n_kept for s in results):
            raise ValueError("Retained document count across shards differs from the deduplication input count")
        rejected = Counter(dict.fromkeys(("gopher_quality_filter", "quality_classify", "classify_nsfw",
                                          "classify_toxic_speech", "empty_after_normalization"), 0))
        for stats in results:
            rejected.update(stats.rejected_by_reason)
        rejected["exact_empty"] = dedup["exact_empty_documents"]
        rejected["minhash"] = dedup["minhash_removed_documents"]
        discarded = rejected.total()
        if n_input != dedup["final_documents"] + discarded:
            raise ValueError("Input document count must equal the final retained count plus rejections across all stages")

        final_dir = output_dir / "deduplicated"
        final_dir.mkdir(exist_ok=True)
        with (final_dir / ".publish.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            report = {
                "input_documents": n_input, "after_filter_documents": dedup["input_documents"],
                "final_documents": dedup["final_documents"], "discarded_documents": discarded,
                "pii_modified_documents": sum(s.n_pii_modified for s in results),
                "rejected_by_reason": rejected,
                "share_of_discards": {k: v / discarded if discarded else 0.0 for k, v in rejected.items()},
                "filter_seconds": filter_seconds, "deduplication": dedup,
                "shards": [vars(s) for s in results],
            }
            for path in shard_paths:
                path.replace(output_dir / path.name)
            final_path.replace(final_dir / "corpus.jsonl")
            report["total_seconds"] = perf_counter() - started
            report_path = staging / "stats.json"
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            report_path.replace(final_dir / "stats.json")

    print(f"Documents remaining after filtering: {dedup['input_documents']:,}, "
          f"after exact line deduplication: {dedup['after_exact_documents']:,}, "
          f"after MinHash deduplication: {dedup['final_documents']:,}. Total time: {report['total_seconds']:.1f}s")
    print(f"Final corpus and statistics: {final_dir}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, help="WET shards to process (default: all shards in english-wet-data)")
    parser.add_argument("--output-dir", type=Path, default=CHAPTER4 / "filtered")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    inputs = args.inputs or sorted((CHAPTER4 / "english-wet-data").glob("*.warc.wet.gz"))
    run_filter_data_pipeline(inputs, args.output_dir, FilterConfig(), args.workers)


if __name__ == "__main__":
    main()
