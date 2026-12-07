"""
从 supplementary_materials/experiments/reports/lm_judge 下的 merged_*_eval_dataset.json（及兜底 summary/jsonl）
汇总 LLM-as-Judge 各实验类型的均值，写入单一 Markdown 表格文件。

运行（项目根）:
  python scripts/summarize_lm_judge_tables.py
"""
from __future__ import annotations

import json
import os
import statistics
from typing import Any, Dict, List, Optional, Tuple

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_LM_JUDGE = os.path.join(_PROJECT_ROOT, "supplementary_materials", "experiments", "reports", "lm_judge")
_OUT = os.path.join(_LM_JUDGE, "LM_JUDGE_SUMMARY_TABLES.md")

DIMS = (
    "correctness",
    "completeness",
    "faithfulness",
    "legal_soundness",
    "hallucination_penalty",
)

# 行顺序：表头第一列（模型显示名）
MODEL_ROWS: List[Tuple[str, str]] = [
    ("Llama3-8B-instruct", "Llama3-8B"),
    ("Mistral-7B-Instruct-v0.3", "Mistral-7B"),
    ("Qwen2.5-7B-instruct", "Qwen2.5-7B"),
    ("Saul-7B-Instruct-v1", "Saul-7B"),
]

# 每个模型主 merged 文件名（不含路径）；rag_jina 为各模型单独 merged
MERGED_MAIN = {
    "Llama3-8B": "merged_Llama3-8B_eval_dataset.json",
    "Mistral-7B": "merged_Mistral-7B_eval_dataset.json",
    "Qwen2.5-7B": "merged_Qwen2.5-7B_eval_dataset.json",
    "Saul-7B": "merged_Saul-7B_eval_dataset.json",
}
MERGED_RAG_JINA = {
    "Llama3-8B": "merged_Llama3-8B_rag_jina_eval_dataset.json",
    "Mistral-7B": "merged_Mistral-7B_rag_jina_eval_dataset.json",
    "Qwen2.5-7B": "merged_Qwen2.5-7B_rag_jina_eval_dataset.json",
    # Saul 的 rag_jina merged 若不存在则从 *_lm_judge.jsonl 回算
    "Saul-7B": "merged_Saul-7B_rag_jina_eval_dataset.json",
}

# (章节标题, key 前缀, 文件名 stem 后缀模板 {mid} 为 Llama3-8B 等, merged 来源 main|rag_jina)
TABLES: List[Tuple[str, str, str, str]] = [
    ("Vanilla：仅官方 Instruct 预训练（无 RAG、无领域 LoRA）", "vanilla_base", "{mid}-Base_results", "main"),
    ("Vanilla + sft_basic（无 RAG）", "vanilla_sft", "{mid}-SFT_results", "main"),
    ("Vanilla + sft_instruct（无 RAG）", "vanilla_sft_instruct", "{mid}-SFT_results", "main"),
    ("RAG + 金标 context + 仅预训练（无 sft_instruct LoRA）", "rag_base", "{mid}-Base_results", "main"),
    ("RAG + 金标 context + sft_instruct", "rag_sft", "{mid}-SFT-RAG_results", "main"),
    ("RAG + Jina 检索 context + 仅预训练（无 sft_instruct LoRA）", "rag_base_context_jina", "{mid}-Base_results", "rag_jina"),
    ("RAG + Jina 检索 context + sft_instruct", "rag_sft_context_jina", "{mid}-SFT-RAG_results", "rag_jina"),
]


def _load_json(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _means_from_merged(exp: Dict[str, Any]) -> Optional[Dict[str, float]]:
    summ = exp.get("summary") or {}
    means = summ.get("means")
    if not isinstance(means, dict):
        return None
    out: Dict[str, float] = {}
    for d in DIMS:
        v = means.get(d)
        if v is None:
            return None
        out[d] = float(v)
    return out


def _means_from_summary(path: str) -> Optional[Dict[str, float]]:
    d = _load_json(path)
    if not d:
        return None
    means = d.get("means")
    if not isinstance(means, dict):
        return None
    out: Dict[str, float] = {}
    for dim in DIMS:
        v = means.get(dim)
        if v is None:
            return None
        out[dim] = float(v)
    return out


def _means_from_jsonl(path: str) -> Optional[Dict[str, float]]:
    if not os.path.isfile(path):
        return None
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    if not rows:
        return None
    acc: Dict[str, List[float]] = {d: [] for d in DIMS}
    for r in rows:
        for d in DIMS:
            if d in r and r[d] is not None:
                acc[d].append(float(r[d]))
    if any(len(acc[d]) == 0 for d in DIMS):
        return None
    return {d: statistics.mean(acc[d]) for d in DIMS}


def _get_means_for_key(merged: Optional[Dict[str, Any]], exp_key: str) -> Optional[Dict[str, float]]:
    if merged:
        exps = merged.get("experiments") or {}
        block = exps.get(exp_key)
        if isinstance(block, dict):
            m = _means_from_merged(block)
            if m:
                return m
    summ_path = os.path.join(_LM_JUDGE, f"{exp_key}_lm_judge_summary.json")
    m = _means_from_summary(summ_path)
    if m:
        return m
    jsonl_path = os.path.join(_LM_JUDGE, f"{exp_key}_lm_judge.jsonl")
    return _means_from_jsonl(jsonl_path)


def _fmt(v: Optional[float]) -> str:
    if v is None:
        return "—"
    return f"{v:.4f}"


def main() -> None:
    merged_cache: Dict[str, Optional[Dict[str, Any]]] = {}

    def get_merged(kind: str, mid: str) -> Optional[Dict[str, Any]]:
        if kind == "main":
            name = MERGED_MAIN[mid]
        else:
            name = MERGED_RAG_JINA.get(mid)
            if not name:
                return None
        ckey = name
        if ckey not in merged_cache:
            merged_cache[ckey] = _load_json(os.path.join(_LM_JUDGE, name))
        return merged_cache[ckey]

    lines: List[str] = []
    lines.append("# LLM-as-Judge 均值汇总表\n")
    lines.append(
        "各表为同一类实验；**行**为模型（顺序固定）；**列**为 Judge 维度均值（229 条样本，与 `merged_*` / summary / jsonl 一致）。\n"
    )
    lines.append(f"维度顺序：`{'`, `'.join(DIMS)}`。\n")

    for title, prefix, stem_tmpl, src in TABLES:
        lines.append(f"\n## {title}\n")
        header = "| 模型 | " + " | ".join(DIMS) + " |"
        sep = "|------|" + "|".join(["----------:" for _ in DIMS]) + "|"
        lines.append(header)
        lines.append(sep)
        for disp, mid in MODEL_ROWS:
            stem = stem_tmpl.format(mid=mid)
            exp_key = f"{prefix}__{stem}"
            merged = get_merged(src, mid)
            means = _get_means_for_key(merged, exp_key)
            cells = [_fmt(means.get(d) if means else None) for d in DIMS]
            lines.append("| " + disp + " | " + " | ".join(cells) + " |")
        lines.append("")

    lines.append("---\n")
    lines.append(
        "**说明**：单元格为 `—` 表示未找到对应 `merged_*_eval_dataset.json` 中的条目，"
        "且无同名的 `*_lm_judge_summary.json` / `*_lm_judge.jsonl` 可回算（通常该实验尚未跑 LLM Judge）。\n"
    )

    os.makedirs(_LM_JUDGE, exist_ok=True)
    with open(_OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines).rstrip() + "\n")
    print(f"Wrote: {_OUT}", flush=True)


if __name__ == "__main__":
    main()
