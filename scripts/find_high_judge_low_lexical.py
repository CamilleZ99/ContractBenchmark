"""
Find samples where LLM-judge composite is high but lexical / BERT metrics are low
(same metric stack as scripts/eval_pipeline.py).
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List, Tuple

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import torch
from bert_score import score as bert_score_fn
from rouge_score import rouge_scorer
from sacrebleu.metrics import BLEU


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def per_sample_lexical(
    predictions: List[str], references: List[str]
) -> Tuple[List[float], List[float]]:
    rs = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    bleu_scorer = BLEU()
    rouge_vals: List[float] = []
    for p, r in zip(predictions, references):
        rouge_vals.append(rs.score(r, p)["rougeL"].fmeasure)
    # sentence-level BLEU: corpus_score on single ref/hyp pair batches
    bleu_vals: List[float] = []
    for p, r in zip(predictions, references):
        b = bleu_scorer.corpus_score([p], [[r]])
        bleu_vals.append(b.score / 100.0)
    return rouge_vals, bleu_vals


def main() -> None:
    eval_rows = load_jsonl(
        os.path.join(_PROJECT_ROOT, "data", "processed", "eval_dataset.jsonl")
    )
    results_path = os.path.join(
        _PROJECT_ROOT,
        "supplementary_materials",
        "experiments",
        "reports",
        "rag_base_context_jina",
        "Llama3-8B-Base_results.json",
    )
    merged_path = os.path.join(
        _PROJECT_ROOT,
        "supplementary_materials",
        "experiments",
        "reports",
        "lm_judge",
        "merged_Llama3-8B_rag_jina_eval_dataset.json",
    )
    results = load_json(results_path)
    merged = load_json(merged_path)
    exp_key = "rag_base_context_jina__Llama3-8B-Base_results"
    per_sample: List[Dict[str, Any]] = merged["experiments"][exp_key]["per_sample"]

    preds: List[str] = results["predictions"]
    refs: List[str] = [r["answer"] for r in eval_rows]
    questions: List[str] = [r["question"] for r in eval_rows]
    rag_ctxs: List[str] = results.get("rag_contexts") or []

    assert len(preds) == len(refs) == len(per_sample), (
        len(preds),
        len(refs),
        len(per_sample),
    )

    judge_by_idx = {int(s["index"]): s for s in per_sample}

    rougeL_list, bleu_list = per_sample_lexical(preds, refs)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, _, bert_f1 = bert_score_fn(
        preds,
        refs,
        lang="en",
        model_type="distilbert-base-uncased",
        device=device,
        batch_size=32,
    )
    bert_list = [float(x) for x in bert_f1.tolist()]

    rows_out: List[Dict[str, Any]] = []
    n = len(preds)
    for i in range(n):
        j = judge_by_idx.get(i)
        if not j:
            continue
        comp = float(j.get("composite_score", 0.0))
        rows_out.append(
            {
                "index": i,
                "composite_score": comp,
                "bertScore_f1": bert_list[i],
                "rougeL": rougeL_list[i],
                "bleu": bleu_list[i],
                "correctness": j.get("correctness"),
                "completeness": j.get("completeness"),
                "faithfulness": j.get("faithfulness"),
                "legal_soundness": j.get("legal_soundness"),
                "hallucination_penalty": j.get("hallucination_penalty"),
            }
        )

    # High judge vs low automatic: prioritize high composite + low BERT + low ROUGE-L
    bert_vals = [r["bertScore_f1"] for r in rows_out]
    rouge_vals = [r["rougeL"] for r in rows_out]
    bert_thr = sorted(bert_vals)[int(0.25 * (len(bert_vals) - 1))]
    rouge_thr = sorted(rouge_vals)[int(0.25 * (len(rouge_vals) - 1))]

    def score_row(r: Dict[str, Any]) -> float:
        if r["composite_score"] < 4.5:
            return -1e9
        # larger gap = more "interesting"
        return r["composite_score"] - 2.0 * r["bertScore_f1"] - 1.0 * r["rougeL"]

    candidates = [
        r
        for r in rows_out
        if r["composite_score"] >= 4.5
        and r["bertScore_f1"] <= bert_thr + 0.02
        and r["rougeL"] <= rouge_thr + 0.05
    ]
    candidates.sort(key=score_row, reverse=True)

    if len(candidates) < 5:
        # relax: high composite, bottom-40% BERT
        bert_thr2 = sorted(bert_vals)[int(0.40 * (len(bert_vals) - 1))]
        candidates = [
            r
            for r in rows_out
            if r["composite_score"] >= 4.5 and r["bertScore_f1"] <= bert_thr2
        ]
        candidates.sort(key=score_row, reverse=True)

    picked: List[int] = []
    chosen: List[Dict[str, Any]] = []
    for r in candidates:
        if r["index"] in picked:
            continue
        chosen.append(r)
        picked.append(r["index"])
        if len(chosen) >= 5:
            break

    md_path = os.path.join(
        _PROJECT_ROOT,
        "supplementary_materials",
        "experiments",
        "reports",
        "lm_judge",
        "high_judge_low_bert_examples_Llama3_rag_base.md",
    )
    lines = [
        "# High LLM-judge vs low lexical/BERT (Llama3-8B-Base, RAG Jina)",
        "",
        "Criteria: `composite_score >= 4.5`, BERTScore-F1 and ROUGE-L in the lower quartile of the run (or relaxed if fewer than 5 hits).",
        "Metrics match `eval_pipeline.py`: `distilbert-base-uncased`, ROUGE-L with stemmer, sentence BLEU (sacrebleu).",
        "",
    ]
    lines.append(
        "| index | composite | BERT F1 | ROUGE-L | BLEU | correctness | completeness | faithfulness | legal | halluc. pen. |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in chosen:
        i = r["index"]
        lines.append(
            f"| {i} | {r['composite_score']:.4f} | {r['bertScore_f1']:.4f} | {r['rougeL']:.4f} | {r['bleu']:.4f} | "
            f"{r['correctness']} | {r['completeness']} | {r['faithfulness']} | {r['legal_soundness']} | {r['hallucination_penalty']} |"
        )
    lines.append("")
    for r in chosen:
        i = r["index"]
        q = questions[i]
        ref = refs[i]
        pred = preds[i]
        ctx = rag_ctxs[i] if i < len(rag_ctxs) else ""
        lines.append(f"## Index {i}")
        lines.append("")
        lines.append("**Question**")
        lines.append("")
        lines.append(q)
        lines.append("")
        lines.append("**Reference**")
        lines.append("")
        lines.append(ref)
        lines.append("")
        lines.append("**Prediction**")
        lines.append("")
        lines.append(pred)
        lines.append("")
        lines.append("**RAG context (truncated)**")
        lines.append("")
        lines.append(ctx[:1200] + ("…" if len(ctx) > 1200 else ""))
        lines.append("")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("Wrote", md_path)
    print("Indices:", [r["index"] for r in chosen])


if __name__ == "__main__":
    main()
