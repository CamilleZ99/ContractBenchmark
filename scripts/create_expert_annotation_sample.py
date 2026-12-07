"""Create the final expert annotation sample from question-level validation rows."""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUESTION_SAMPLE = (
    PROJECT_ROOT / "data" / "data_for_validation" / "validation_sample_stratified_20pct.jsonl"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "data_for_validation"
DEFAULT_SEED = 20260616
TARGET_PER_SETTING_MODEL = 15


RUNS = [
    ("Base", "Llama3-8B", "vanilla_base", "Llama3-8B-Base_results.json"),
    ("Base", "Mistral-7B", "vanilla_base", "Mistral-7B-Base_results.json"),
    ("Base", "Qwen2.5-7B", "vanilla_base", "Qwen2.5-7B-Base_results.json"),
    ("Base", "Saul-7B", "vanilla_base", "Saul-7B-Base_results.json"),
    ("SFT", "Llama3-8B", "vanilla_sft_instruct", "Llama3-8B-SFT_results.json"),
    ("SFT", "Mistral-7B", "vanilla_sft_instruct", "Mistral-7B-SFT_results.json"),
    ("SFT", "Qwen2.5-7B", "vanilla_sft_instruct", "Qwen2.5-7B-SFT_results.json"),
    ("SFT", "Saul-7B", "vanilla_sft_instruct", "Saul-7B-SFT_results.json"),
    ("RAG", "Llama3-8B", "rag_base_context_jina", "Llama3-8B-Base_results.json"),
    ("RAG", "Mistral-7B", "rag_base_context_jina", "Mistral-7B-Base_results.json"),
    ("RAG", "Qwen2.5-7B", "rag_base_context_jina", "Qwen2.5-7B-Base_results.json"),
    ("RAG", "Saul-7B", "rag_base_context_jina", "Saul-7B-Base_results.json"),
    ("RAG+SFT", "Llama3-8B", "rag_sft_context_jina", "Llama3-8B-SFT-RAG_results.json"),
    ("RAG+SFT", "Mistral-7B", "rag_sft_context_jina", "Mistral-7B-SFT-RAG_results.json"),
    ("RAG+SFT", "Qwen2.5-7B", "rag_sft_context_jina", "Qwen2.5-7B-SFT-RAG_results.json"),
    ("RAG+SFT", "Saul-7B", "rag_sft_context_jina", "Saul-7B-SFT-RAG_results.json"),
]


SCORE_BUCKETS = [
    ("low", 0.0, 2.0),
    ("middle", 2.0, 4.0),
    ("high", 4.0, 5.000001),
]


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: List[Dict[str, Any]], fields: List[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_results(report_dir: str, filename: str) -> Dict[str, Any]:
    path = PROJECT_ROOT / "supplementary_materials" / "experiments" / "reports" / report_dir / filename
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    data["_results_path"] = path
    return data


def load_judge(report_dir: str, filename: str) -> Dict[int, Dict[str, Any]]:
    stem = Path(filename).stem
    path = PROJECT_ROOT / "supplementary_materials" / "experiments" / "reports" / "lm_judge" / f"{report_dir}__{stem}_lm_judge.jsonl"
    rows = load_jsonl(path)
    return {int(row["index"]): row for row in rows}


def score_bucket(score: float) -> str:
    for name, lo, hi in SCORE_BUCKETS:
        if lo <= score < hi:
            return name
    return "unknown"


def int_field(row: Dict[str, Any], key: str) -> int | None:
    value = row.get(key)
    if value is not None:
        return int(value)
    raw = str(row.get("raw_response", ""))
    match = re.search(rf'"{re.escape(key)}"\s*:\s*(\d+)', raw)
    if match:
        return int(match.group(1))
    return None


def composite_from_judge(row: Dict[str, Any]) -> float:
    if row.get("composite_score") is not None:
        return float(row["composite_score"])
    correctness = int_field(row, "correctness")
    completeness = int_field(row, "completeness")
    faithfulness = int_field(row, "faithfulness")
    legal_soundness = int_field(row, "legal_soundness")
    hallucination_penalty = int_field(row, "hallucination_penalty")
    if None in (
        correctness,
        completeness,
        faithfulness,
        legal_soundness,
        hallucination_penalty,
    ):
        raise ValueError(f"Cannot recover judge scores for index {row.get('index')}")
    avg4 = (correctness + completeness + faithfulness + legal_soundness) / 4.0
    return round(avg4 * (1.0 - 0.25 * (hallucination_penalty / 4.0)), 4)


def base_quota_for_buckets(target: int, bucket_counts: Counter) -> Dict[str, int]:
    non_empty = [b for b, *_ in SCORE_BUCKETS if bucket_counts[b] > 0]
    if not non_empty:
        return {}

    quota = {b: min(bucket_counts[b], target // len(non_empty)) for b in non_empty}
    while sum(quota.values()) < target:
        candidates = sorted(
            non_empty,
            key=lambda b: (bucket_counts[b] - quota[b], b),
            reverse=True,
        )
        progressed = False
        for b in candidates:
            if quota[b] < bucket_counts[b]:
                quota[b] += 1
                progressed = True
                break
        if not progressed:
            break
    return quota


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--question-sample", type=Path, default=DEFAULT_QUESTION_SAMPLE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--target-per-setting-model", type=int, default=TARGET_PER_SETTING_MODEL)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    question_rows = load_jsonl(args.question_sample)
    question_by_index = {int(row["source_index"]): row for row in question_rows}

    pool: List[Dict[str, Any]] = []
    for setting, model, report_dir, filename in RUNS:
        results = load_results(report_dir, filename)
        judges = load_judge(report_dir, filename)
        predictions = results["predictions"]
        for source_index, qrow in question_by_index.items():
            judge = judges[source_index]
            llm_composite = composite_from_judge(judge)
            pool.append(
                {
                    "row_id": qrow["row_id"],
                    "source_index": source_index,
                    "question_sample_id": qrow["sample_id"],
                    "source_row_key": qrow["source_row_key"],
                    "family": qrow["family"],
                    "type": qrow["type"],
                    "original_type": qrow["original_type"],
                    "contract": qrow["contract"],
                    "section": qrow["section"],
                    "question": qrow["question"],
                    "context": qrow["context"],
                    "reference_answer": qrow["answer"],
                    "candidate_answer": predictions[source_index],
                    "setting": setting,
                    "model": model,
                    "experiment_name": results.get("experiment_name", ""),
                    "results_json": str(results["_results_path"].relative_to(PROJECT_ROOT)),
                    "answer_stratum_id": f"{setting}__{model}",
                    "score_bucket": score_bucket(llm_composite),
                    "llm_correctness": int_field(judge, "correctness"),
                    "llm_completeness": int_field(judge, "completeness"),
                    "llm_faithfulness": int_field(judge, "faithfulness"),
                    "llm_legal_soundness": int_field(judge, "legal_soundness"),
                    "llm_hallucination_penalty": int_field(judge, "hallucination_penalty"),
                    "llm_composite_score": llm_composite,
                    "answer_sampling_seed": args.seed,
                    "answer_sampling_rule": "setting_model_score_bucket_v1",
                }
            )

    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in pool:
        grouped[(row["setting"], row["model"])].append(row)

    selected: List[Dict[str, Any]] = []
    allocation_rows: List[Dict[str, Any]] = []
    for (setting, model), rows in sorted(grouped.items()):
        by_bucket: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for row in rows:
            by_bucket[row["score_bucket"]].append(row)
        for bucket_rows in by_bucket.values():
            rng.shuffle(bucket_rows)

        bucket_counts = Counter(row["score_bucket"] for row in rows)
        quota = base_quota_for_buckets(args.target_per_setting_model, bucket_counts)
        picked: List[Dict[str, Any]] = []
        for bucket, n in quota.items():
            picked.extend(by_bucket[bucket][:n])

        picked_keys = {(r["source_index"], r["setting"], r["model"]) for r in picked}
        for bucket in ("low", "middle", "high"):
            allocation_rows.append(
                {
                    "setting": setting,
                    "model": model,
                    "score_bucket": bucket,
                    "candidate_n": bucket_counts[bucket],
                    "sample_n": sum(1 for r in picked if r["score_bucket"] == bucket),
                }
            )

        for rank, row in enumerate(sorted(picked, key=lambda r: (r["score_bucket"], r["source_index"])), start=1):
            row["answer_stratum_size"] = len(rows)
            row["answer_stratum_sample_n"] = len(picked)
            row["answer_stratum_rank"] = rank
            row["selected_for_expert_annotation"] = (
                row["source_index"], row["setting"], row["model"]
            ) in picked_keys
            selected.append(row)

    rng.shuffle(selected)
    for expert_item_id, row in enumerate(selected, start=1):
        row["expert_item_id"] = f"EA{expert_item_id:04d}"

    blind_fields = [
        "expert_item_id",
        "family",
        "type",
        "original_type",
        "contract",
        "section",
        "question",
        "context",
        "reference_answer",
        "candidate_answer",
        "expert_correctness",
        "expert_completeness",
        "expert_faithfulness",
        "expert_legal_soundness",
        "expert_hallucination_penalty",
        "expert_notes",
    ]
    blind_rows = []
    for row in selected:
        blind = {k: row.get(k, "") for k in blind_fields}
        for k in blind_fields:
            blind.setdefault(k, "")
        blind_rows.append(blind)

    full_fields = [
        "expert_item_id",
        "row_id",
        "source_index",
        "question_sample_id",
        "source_row_key",
        "family",
        "type",
        "original_type",
        "contract",
        "section",
        "setting",
        "model",
        "experiment_name",
        "score_bucket",
        "llm_correctness",
        "llm_completeness",
        "llm_faithfulness",
        "llm_legal_soundness",
        "llm_hallucination_penalty",
        "llm_composite_score",
        "question",
        "context",
        "reference_answer",
        "candidate_answer",
    ]

    write_jsonl(args.output_dir / "expert_annotation_sample_blind.jsonl", blind_rows)
    write_csv(args.output_dir / "expert_annotation_sample_blind.csv", blind_rows, blind_fields)
    write_jsonl(args.output_dir / "expert_annotation_sample_with_metadata.jsonl", selected)
    write_csv(args.output_dir / "expert_annotation_sample_with_metadata.csv", selected, full_fields)
    write_csv(
        args.output_dir / "expert_annotation_answer_strata_allocation.csv",
        allocation_rows,
        ["setting", "model", "score_bucket", "candidate_n", "sample_n"],
    )

    manifest = {
        "question_sample": str(args.question_sample.relative_to(PROJECT_ROOT)),
        "candidate_pool_n": len(pool),
        "sample_n": len(selected),
        "target_per_setting_model": args.target_per_setting_model,
        "random_seed": args.seed,
        "setting_counts": dict(Counter(row["setting"] for row in selected)),
        "model_counts": dict(Counter(row["model"] for row in selected)),
        "score_bucket_counts": dict(Counter(row["score_bucket"] for row in selected)),
        "outputs": {
            "blind_csv": "data/data_for_validation/expert_annotation_sample_blind.csv",
            "blind_jsonl": "data/data_for_validation/expert_annotation_sample_blind.jsonl",
            "metadata_csv": "data/data_for_validation/expert_annotation_sample_with_metadata.csv",
            "metadata_jsonl": "data/data_for_validation/expert_annotation_sample_with_metadata.jsonl",
            "answer_strata_allocation_csv": "data/data_for_validation/expert_annotation_answer_strata_allocation.csv",
        },
    }
    (args.output_dir / "expert_annotation_sample_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
