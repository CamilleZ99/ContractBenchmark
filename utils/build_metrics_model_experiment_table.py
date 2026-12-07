"""
从 supplementary_materials/experiments/reports 下各子目录（排除 backup_not_for_experiment）读取 *_results*.json，
汇总 ROUGE-L / BLEU / BERTScore-F1，写入 supplementary_materials/experiments/reports/metrics_model_experiment_table.md。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

DEFAULT_REPORTS = os.path.join(_PROJECT_ROOT, "supplementary_materials", "experiments", "reports")
DEFAULT_OUT = os.path.join(DEFAULT_REPORTS, "metrics_model_experiment_table.md")

# 已知子目录 → 表头（按「新分类」：与目录名一一对应）
KNOWN_CATEGORY_ORDER: List[Tuple[str, str]] = [
    ("vanilla_base", "Base (vanilla)"),
    ("vanilla_sft", "SFT basic (vanilla)"),
    ("vanilla_sft_instruct", "SFT instruct (vanilla)"),
    ("rag_base", "RAG + Base"),
    ("rag_sft", "RAG + SFT instruct"),
]

# 报告子目录名 → 汇总表中的逻辑类别（与 KNOWN_CATEGORY_ORDER 左列一致）
_CATEGORY_DIR_ALIASES: Dict[str, str] = {
    "rag_base_context_jina": "rag_base",
    "rag_sft_context_jina": "rag_sft",
}

_RESULTS_GLOB = re.compile(r".*_results.*\.json$", re.IGNORECASE)


def _model_family(experiment_name: str) -> str:
    n = (experiment_name or "").strip()
    # eval_pipeline 自定义 name 可能带 _results_test_subset 等后缀
    n = re.sub(r"_results_test_subset$", "", n, flags=re.IGNORECASE)
    for suf in ("-SFT-RAG", "-SFT", "-Base"):
        if n.endswith(suf):
            return n[: -len(suf)]
    return n


def _parse_lm_judge_exp_key(exp_key: str) -> Optional[Tuple[str, str]]:
    """vanilla_base__Qwen2.5-7B-Base_results -> (vanilla_base, Qwen2.5-7B)。"""
    if "__" not in exp_key:
        return None
    cat, rest = exp_key.split("__", 1)
    if rest.endswith("_results"):
        exp_name = rest[: -len("_results")]
    else:
        exp_name = rest
    return cat, _model_family(exp_name)


def _fmt_cell(metrics: Optional[Dict[str, Any]]) -> str:
    if not metrics:
        return "-"
    rl = metrics.get("rougeL")
    bl = metrics.get("bleu")
    bf = metrics.get("bertScore_f1")
    if rl is None and bl is None and bf is None:
        return "-"

    def f4(x: Any) -> str:
        if x is None:
            return "-"
        try:
            return f"{float(x):.4f}"
        except (TypeError, ValueError):
            return "-"

    return f"{f4(rl)} / {f4(bl)} / {f4(bf)}"


def _collect(reports_root: str) -> Tuple[Dict[str, Dict[str, Dict[str, Any]]], List[str]]:
    """
    Returns:
      data[category_dir][model_family] = raw bundle with at least metrics
      extra_categories: unknown sibling dir names that had results
    """
    data: Dict[str, Dict[str, Dict[str, Any]]] = {}
    extra: List[str] = []

    skip = {"backup_not_for_experiment", "lm_judge"}
    if not os.path.isdir(reports_root):
        raise FileNotFoundError(reports_root)

    known_cat_dirs = {k for k, _ in KNOWN_CATEGORY_ORDER}

    for name in sorted(os.listdir(reports_root)):
        if name in skip or name.startswith("."):
            continue
        cat_path = os.path.join(reports_root, name)
        if not os.path.isdir(cat_path):
            continue
        canon = _CATEGORY_DIR_ALIASES.get(name, name)
        found_any = False
        for fn in sorted(os.listdir(cat_path)):
            if not _RESULTS_GLOB.match(fn):
                continue
            fp = os.path.join(cat_path, fn)
            if not os.path.isfile(fp):
                continue
            found_any = True
            with open(fp, "r", encoding="utf-8") as f:
                bundle = json.load(f)
            exp = bundle.get("experiment_name") or os.path.splitext(fn)[0]
            fam = _model_family(str(exp))
            data.setdefault(canon, {})[fam] = bundle
        if found_any and canon not in known_cat_dirs and name == canon:
            extra.append(name)

    return data, sorted(set(extra))


def _markdown_table(
    by_cat: Dict[str, Dict[str, Dict[str, Any]]],
    extra_cats: List[str],
) -> str:
    categories: List[Tuple[str, str]] = list(KNOWN_CATEGORY_ORDER)
    for ec in extra_cats:
        categories.append((ec, ec))

    ms = set()
    for _cat_dir, rows in by_cat.items():
        for m in rows.keys():
            ms.add(m)
    all_models = sorted(ms, key=lambda x: (x.lower(), x))

    cat_dirs = [d for d, _ in categories]
    col_labels = [lbl for _, lbl in categories]

    def cell(cat_dir: str, model: str) -> str:
        b = by_cat.get(cat_dir, {}).get(model)
        if not b:
            return "-"
        return _fmt_cell(b.get("metrics"))

    # column widths: max of header and cells
    ncols = 1 + len(cat_dirs)
    headers = ["Model"] + col_labels
    rows: List[List[str]] = []
    for model in all_models:
        rows.append([model] + [cell(cd, model) for cd in cat_dirs])

    widths = [len(h) for h in headers]
    for r in rows:
        for i, c in enumerate(r):
            widths[i] = max(widths[i], len(c))

    def fmt_row(cells: List[str]) -> str:
        parts = [cells[i].ljust(widths[i]) for i in range(len(cells))]
        return "| " + " | ".join(parts) + " |"

    lines = [
        "# Metrics Matrix (Model × Experiment)",
        "",
        "> 自动由 `utils/build_metrics_model_experiment_table.py` 从 `supplementary_materials/experiments/reports/` 汇总（已排除 `backup_not_for_experiment/`、`lm_judge/`）。",
        "> 单元格格式：`ROUGE-L / BLEU / BERTScore-F1`。",
        "> **vanilla_***：`eval_dataset.jsonl`（229 条）。**RAG + Base / RAG + SFT instruct** 当前由 `rag_base_context_jina/`、`rag_sft_context_jina/` 的结果汇总（与 `eval_pipeline` 写入的 `metrics` 一致；context 为检索注入，见各 `*_results.json` 的 `rag_context_source`）。`vanilla_sft` 用 `sft_basic`，`vanilla_sft_instruct` 与 `rag_sft` 用 `sft_instruct`。",
        "",
        fmt_row(headers),
        "| " + " | ".join("-" * w for w in widths) + " |",
    ]
    for r in rows:
        lines.append(fmt_row(r))
    lines.append("")
    return "\n".join(lines)


def _lm_judge_merged_paths(lm_dir: str) -> List[str]:
    """优先全量 merged，再按文件名合并各 model 的 partial merged（仅填补空缺）。"""
    paths: List[str] = []
    if not os.path.isdir(lm_dir):
        return paths
    full = os.path.join(lm_dir, "lm_judge_merged_eval_dataset.json")
    if os.path.isfile(full):
        paths.append(full)
    for fn in sorted(os.listdir(lm_dir)):
        if fn.startswith("merged_") and fn.endswith("_eval_dataset.json"):
            p = os.path.join(lm_dir, fn)
            if os.path.normpath(p) != os.path.normpath(full):
                paths.append(p)
    return paths


def _load_lm_judge_means(lm_dir: str) -> Tuple[Dict[Tuple[str, str], Dict[str, Any]], Optional[str]]:
    """(category_dir, model_family) -> summary means；先读到的 merged 优先（全量应放前）。"""
    grid: Dict[Tuple[str, str], Dict[str, Any]] = {}
    judge_model: Optional[str] = None
    for mp in _lm_judge_merged_paths(lm_dir):
        try:
            with open(mp, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue
        if judge_model is None:
            jm = (data.get("judge_model") or "").strip()
            if jm:
                judge_model = jm
        exps = data.get("experiments")
        if not isinstance(exps, dict):
            continue
        for k, v in exps.items():
            loc = _parse_lm_judge_exp_key(str(k))
            if loc is None:
                continue
            if loc in grid:
                continue
            if not isinstance(v, dict):
                continue
            summ = v.get("summary")
            if not isinstance(summ, dict) or summ.get("status") != "ok":
                continue
            means = summ.get("means")
            if not isinstance(means, dict):
                continue
            grid[loc] = means
    return grid, judge_model


def _fmt_lm_cell(means: Optional[Dict[str, Any]]) -> str:
    """composite; C/M/F/L=…; h=…（无 | 字符，避免破坏 Markdown 表）。"""
    if not means:
        return "-"
    cs = means.get("composite_score")
    if cs is None:
        return "-"
    try:
        comp = float(cs)
    except (TypeError, ValueError):
        return "-"
    parts: List[str] = []
    for key in ("correctness", "completeness", "faithfulness", "legal_soundness"):
        v = means.get(key)
        if v is None:
            parts.append("-")
        else:
            try:
                parts.append(f"{float(v):.2f}")
            except (TypeError, ValueError):
                parts.append("-")
    hp_s = "-"
    hp = means.get("hallucination_penalty")
    if hp is not None:
        try:
            hp_s = f"{float(hp):.2f}"
        except (TypeError, ValueError):
            pass
    # 禁止使用 | 以免破坏 Markdown 表格
    return f"{comp:.3f}; C/M/F/L={','.join(parts)}; h={hp_s}"


def _markdown_lm_judge_table(
    lm_grid: Dict[Tuple[str, str], Dict[str, Any]],
    judge_model: Optional[str],
    categories: List[Tuple[str, str]],
    all_models: List[str],
) -> str:
    cat_dirs = [d for d, _ in categories]
    col_labels = [lbl for _, lbl in categories]

    def lm_cell(cat_dir: str, model: str) -> str:
        return _fmt_lm_cell(lm_grid.get((cat_dir, model)))

    headers = ["Model"] + [f"{lbl} (LMJ)" for lbl in col_labels]
    rows_data: List[List[str]] = [[m] + [lm_cell(cd, m) for cd in cat_dirs] for m in all_models]

    widths = [len(h) for h in headers]
    for r in rows_data:
        for i, c in enumerate(r):
            widths[i] = max(widths[i], len(c))

    def fmt_row(cells: List[str]) -> str:
        parts = [cells[i].ljust(widths[i]) for i in range(len(cells))]
        return "| " + " | ".join(parts) + " |"

    jm = judge_model or "(unknown)"
    lines = [
        "## LLM-as-Judge（`eval_dataset`，全量样本均值）",
        "",
        f"> Judge：`{jm}`。单元格：`composite; C/M/F/L=…; h=…`（四维与 hallucination_penalty 均值，同 `lm_judge_eval.py` summary）。",
        "",
        fmt_row(headers),
        "| " + " | ".join("-" * w for w in widths) + " |",
    ]
    for r in rows_data:
        lines.append(fmt_row(r))
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports-root", default=DEFAULT_REPORTS)
    ap.add_argument("--output", default=DEFAULT_OUT)
    args = ap.parse_args()

    reports_root = os.path.normpath(args.reports_root)
    by_cat, extra = _collect(reports_root)
    md = _markdown_table(by_cat, extra)

    categories: List[Tuple[str, str]] = list(KNOWN_CATEGORY_ORDER)
    for ec in extra:
        categories.append((ec, ec))
    ms = set()
    for _cat_dir, rows in by_cat.items():
        for m in rows.keys():
            ms.add(m)
    all_models = sorted(ms, key=lambda x: (x.lower(), x))

    lm_dir = os.path.join(reports_root, "lm_judge")
    lm_grid, judge_model = _load_lm_judge_means(lm_dir)
    md += "\n" + _markdown_lm_judge_table(lm_grid, judge_model, categories, all_models)

    out = os.path.normpath(args.output)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"Wrote {out}", flush=True)
    if extra:
        print(f"Note: extra categories (columns appended): {extra}", flush=True)


if __name__ == "__main__":
    main()
