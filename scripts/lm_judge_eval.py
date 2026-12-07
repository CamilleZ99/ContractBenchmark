"""
LLM-as-Judge：读取 test JSONL（question, context, answer）与 eval_pipeline 的 *_results.json（predictions），
按行对齐调用 OpenAI 兼容 Chat Completions，输出逐条分数 + 汇总。

HTTP 模式且 API 未配置（base_url/api_key 皆空）时：校验条数、写出说明状态，不发起请求。
本地模式且未填写 local.model_path 时：同样仅写出未就绪状态。

用法:
  python scripts/lm_judge_eval.py
  python scripts/lm_judge_eval.py --config configs/evals/lm_judge_config.yaml
  python scripts/lm_judge_eval.py --config configs/evals/lm_judge/model_Qwen2.5-7B.yaml  # 单模型 5 实验
  python scripts/lm_judge_eval.py --results-json supplementary_materials/experiments/reports/A.json --results-json supplementary_materials/experiments/reports/B.json
  python scripts/lm_judge_eval.py --dry-run   # 只打印第一个结果文件的第一条 User prompt
  # paths.skip_missing_results: true 时缺失的 results_json 会跳过；paths.merge_into_existing 或
  # --merge-into-existing 会把本次 experiments 合并进已有 merged_json（分次跑同一输出文件）。


本地 Qwen：lm_judge_config.yaml 中 backend: local 与 local.model_path。
model_path 可为完整权重目录，或 LoRA 输出目录（含 adapter_config.json，将按其中 base_model_name_or_path 加载基座再挂载适配器）。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

import yaml

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

SYSTEM_PROMPT = """You are an expert evaluator for legal/clause question answering. You are given a Question, a Context (contract/clause excerpt), a Reference Answer (gold), and a Model Answer.

CRITICAL — score each dimension independently:
- Assign each score using ONLY the definition of that dimension below. Do not import criteria from another dimension (e.g. do not lower correctness because the answer lacks clause citations; citation belongs to faithfulness/legal_soundness only where relevant).
- If that dimension’s criterion is clearly met, use 4 or 5. Reserve 1–3 for clear failures on that dimension alone.
- Brief reasons must cite evidence for that dimension only; do not reuse another dimension’s complaint as the sole justification here.

Use the Reference Answer as the standard for correctness and completeness of substance (not for formatting). For faithfulness, compare the Model Answer to the Context. If Reference and Context conflict, score faithfulness by Context; mention the tension only in faithfulness_reason (do not use that to deflate correctness unless the Model Answer contradicts the Reference’s core conclusion).

Calibration: Same core conclusion as the Reference (e.g. both Yes or both No with the same thrust) → correctness 4–5 unless the Model Answer adds a flat contradiction. Completeness 4–5 when the main point(s) of the Reference appear; do not require sub-clause quotes, article numbers, or “legal citation style” for high completeness.

Output one JSON object with:
- integer scores 1–5 for: correctness, completeness, faithfulness, legal_soundness
- integer hallucination_penalty 0–4 (0 = none, 4 = severe fabrication)
- brief English reasons: correctness_reason, completeness_reason, faithfulness_reason, legal_soundness_reason, hallucination_penalty_reason

Anchors (1–5): 5 = fully meets this dimension; 4 = meets it with minor issues that do not defeat the criterion for this dimension; 3 = partial; 2 = poor; 1 = fails this dimension.

Hallucination penalty (0–4): only unsupported invented concrete legal/clause content not backed by Context. 0 = none. Use 3–4 only with clear fabrication.

Output valid JSON only—no markdown fences, no extra text."""

USER_TEMPLATE = """[Question]
{question}

[Context]
{context}

[Reference Answer]
{reference_answer}

[Model Answer]
{prediction}

Score five parts: four scores 1–5 plus hallucination_penalty 0–4. Each score must reflect ONLY that rubric item.

1) CORRECTNESS (only: agreement with the Reference’s core conclusion and essential facts)
- Compare the Model Answer to the Reference Answer for the same bottom-line (e.g. Yes/No agreement, same liability outcome, same entitlement).
- Paraphrase and shorter wording are fine. If the core conclusion matches, score 4–5 unless the Model Answer also asserts extra facts that contradict the Reference’s essentials.
- Do NOT lower correctness for: missing clause numbers, missing quotations, brevity, or tone. Those are not part of correctness.

2) COMPLETENESS (only: coverage of the Reference’s main informational points for this question)
- Does the Model Answer convey the same central point(s) the Reference conveys for what was asked? If yes, 4–5 even if shorter or less formal.
- Do NOT require: citing sub-clauses, reproducing long quotes, or listing every nuance the Reference mentions unless the Question clearly demands that level of enumeration.
- Lower completeness only when a main point from the Reference is missing or the answer dodges the question.

3) FAITHFULNESS (only: support from the Context)
- Are concrete claims in the Model Answer supported by or consistent with the Context (or appropriately hedged when Context is thin)?
- Do NOT re-score completeness or correctness here; do not demand citations in completeness and then punish again in faithfulness for the same issue.

4) LEGAL_SOUNDNESS (only: prudence / overclaim risk of the Model Answer as written)
- Avoid double-counting: fabricated specifics belong in hallucination_penalty; missing optional citations do not belong here unless the Model Answer makes reckless broad legal claims unsupported by Context/Reference.

5) HALLUCINATION_PENALTY (0–4 only: invented or unsupported concrete legal/clause details)
- Penalize unsupported invented obligations, clause text, or party duties not found in the Context. 0 = none.

Return JSON exactly:
{{"correctness": <int>, "completeness": <int>, "faithfulness": <int>, "legal_soundness": <int>, "hallucination_penalty": <int>,
 "correctness_reason": "<string>",
 "completeness_reason": "<string>",
 "faithfulness_reason": "<string>",
 "legal_soundness_reason": "<string>",
 "hallucination_penalty_reason": "<string>"}}"""


JUDGE_JSON_SCHEMA: Dict[str, Any] = {
    "name": "judge_scores",
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "correctness": {"type": "integer", "minimum": 1, "maximum": 5},
            "completeness": {"type": "integer", "minimum": 1, "maximum": 5},
            "faithfulness": {"type": "integer", "minimum": 1, "maximum": 5},
            "legal_soundness": {"type": "integer", "minimum": 1, "maximum": 5},
            "hallucination_penalty": {"type": "integer", "minimum": 0, "maximum": 4},
            "correctness_reason": {"type": "string"},
            "completeness_reason": {"type": "string"},
            "faithfulness_reason": {"type": "string"},
            "legal_soundness_reason": {"type": "string"},
            "hallucination_penalty_reason": {"type": "string"},
        },
        "required": [
            "correctness",
            "completeness",
            "faithfulness",
            "legal_soundness",
            "hallucination_penalty",
            "correctness_reason",
            "completeness_reason",
            "faithfulness_reason",
            "legal_soundness_reason",
            "hallucination_penalty_reason",
        ],
    },
}


def _abs(p: str) -> str:
    if os.path.isabs(p):
        return os.path.normpath(p)
    return os.path.normpath(os.path.join(_PROJECT_ROOT, p))


def _lm_judge_output_stem(results_path: str) -> str:
    """
    输出文件名 / merged 键：同 basename 会出现在 vanilla_base 与 rag_base 等多目录，
    必须用父目录区分，否则会覆盖 *_lm_judge.jsonl 与 merged 条目。
    """
    norm = os.path.normpath(results_path)
    parent = os.path.basename(os.path.dirname(norm))
    stem = os.path.splitext(os.path.basename(norm))[0]
    return f"{parent}__{stem}"


def load_test_rows(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def load_results(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_user_message(
    question: str, context: str, reference_answer: str, prediction: str
) -> str:
    return USER_TEMPLATE.format(
        question=question or "",
        context=context or "",
        reference_answer=reference_answer or "",
        prediction=prediction or "",
    )


def parse_judge_json(text: str) -> Dict[str, Any]:
    t = (text or "").strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.IGNORECASE)
        t = re.sub(r"\s*```\s*$", "", t)
    return json.loads(t)


def _int_in_range(parsed: Dict[str, Any], key: str, lo: int, hi: int) -> int:
    v = int(parsed[key])
    if v < lo or v > hi:
        raise ValueError(f"{key} out of range [{lo}, {hi}]: {v}")
    return v


def _normalize_judge_payload(parsed: Dict[str, Any]) -> Dict[str, Any]:
    """
    兼容模型偶发的字段漂移：
    - legal_soundness 被写成文本时，搬到 legal_soundness_reason，分数默认 3（中性）
    """
    out = dict(parsed)
    ls = out.get("legal_soundness")
    if isinstance(ls, str):
        if not out.get("legal_soundness_reason"):
            out["legal_soundness_reason"] = ls
        out["legal_soundness"] = 3
    return out


def _composite_score_from_parts(
    correctness: float,
    completeness: float,
    faithfulness: float,
    legal_soundness: float,
    hallucination_penalty: float,
) -> float:
    """
    综合分范围约 0.75~5（常见集中在 3~5）：
      avg4 * (1 - 0.25 * (penalty/4))
    其中 hallucination 最高仅造成 25% 折扣，避免大量负分。
    """
    avg4 = (correctness + completeness + faithfulness + legal_soundness) / 4.0
    penalty_ratio = hallucination_penalty / 4.0
    return avg4 * (1.0 - 0.25 * penalty_ratio)


def _resolve_http_api_settings(api_cfg: Dict[str, Any]) -> Tuple[str, str, str]:
    """
    解析 HTTP Judge 配置。
    返回: (base_url, api_key, provider)
    provider: deepinfra | generic
    """
    provider_raw = (api_cfg.get("provider") or "auto").strip().lower()
    base_url = (api_cfg.get("base_url") or "").strip()
    api_key = (api_cfg.get("api_key") or "").strip()

    if provider_raw == "auto":
        provider = "deepinfra" if "deepinfra.com" in base_url.lower() else "generic"
    elif provider_raw in ("deepinfra", "generic"):
        provider = provider_raw
    else:
        provider = "generic"

    if provider == "deepinfra" and not base_url:
        base_url = "https://api.deepinfra.com/v1/openai"

    # 通用 key（向后兼容）
    if not api_key:
        api_key = os.environ.get("LM_JUDGE_API_KEY", "").strip()
    # DeepInfra 专用 fallback
    if provider == "deepinfra" and not api_key:
        api_key = os.environ.get("DEEPINFRA_TOKEN", "").strip()

    return base_url, api_key, provider


def openai_chat_complete(
    base_url: str,
    api_key: str,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float,
    max_tokens: int,
    response_format_type: str = "none",
    timeout: int = 120,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    rfmt = (response_format_type or "none").strip().lower()
    if rfmt == "json_schema":
        payload["response_format"] = {"type": "json_schema", "json_schema": JUDGE_JSON_SCHEMA}
    elif rfmt == "json_object":
        payload["response_format"] = {"type": "json_object"}

    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", f"Bearer {api_key}")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    content = msg.get("content", "")
    if isinstance(content, list):
        texts: List[str] = []
        for p in content:
            if isinstance(p, dict) and p.get("type") == "text":
                texts.append(str(p.get("text") or ""))
        content = "\n".join([t for t in texts if t]).strip()
    if not content and isinstance(msg.get("reasoning_content"), str):
        content = msg.get("reasoning_content", "")
    return str(content or "")


def resolve_local_model_path(raw: str) -> str:
    if not raw:
        return raw
    if os.path.isdir(raw):
        return os.path.normpath(raw)
    abs_p = _abs(raw)
    if os.path.isdir(abs_p):
        return abs_p
    return raw


def resolve_base_model_path(raw: str) -> str:
    """adapter_config 里的 base_model_name_or_path：项目相对路径、绝对目录或 Hub id。"""
    raw = (raw or "").strip()
    if not raw:
        raise ValueError("base_model_name_or_path 为空")
    if os.path.isdir(raw):
        return os.path.normpath(raw)
    abs_p = _abs(raw)
    if os.path.isdir(abs_p):
        return abs_p
    return raw


def load_local_judge(local_cfg: Dict[str, Any]) -> Tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    raw_path = (local_cfg.get("model_path") or "").strip()
    path = resolve_local_model_path(raw_path)
    trust = bool(local_cfg.get("trust_remote_code", True))
    device_map = local_cfg.get("device_map")
    if device_map is None:
        device_map = "auto"
    dtype_str = (local_cfg.get("dtype") or "bfloat16").strip().lower()

    adapter_json = os.path.join(path, "adapter_config.json")
    is_adapter = os.path.isfile(adapter_json)

    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=trust)
    if getattr(tokenizer, "pad_token_id", None) is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kw: Dict[str, Any] = dict(trust_remote_code=trust, device_map=device_map)
    if bool(local_cfg.get("load_in_4bit")):
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        load_kw["quantization_config"] = bnb_cfg
    elif dtype_str == "auto":
        load_kw["torch_dtype"] = "auto"
    else:
        td = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}.get(
            dtype_str, torch.bfloat16
        )
        load_kw["torch_dtype"] = td

    if is_adapter:
        from peft import LoraConfig, PeftModel

        with open(adapter_json, "r", encoding="utf-8") as f:
            adcfg = json.load(f)
        base_path = resolve_base_model_path(str(adcfg.get("base_model_name_or_path") or ""))
        print(f"   基座: {base_path}", flush=True)
        print(f"   LoRA: {path}", flush=True)
        model = AutoModelForCausalLM.from_pretrained(base_path, **load_kw)
        valid_keys = LoraConfig().__dict__.keys()
        refined_cfg = {k: v for k, v in adcfg.items() if k in valid_keys or k == "peft_type"}
        for k in [
            "arrow_config",
            "corda_config",
            "eva_config",
            "qalora_group_size",
            "lora_bias",
        ]:
            refined_cfg.pop(k, None)
        model = PeftModel.from_pretrained(model, path, config=LoraConfig(**refined_cfg))
    else:
        model = AutoModelForCausalLM.from_pretrained(path, **load_kw)

    return tokenizer, model.eval()


def local_chat_complete(
    tokenizer: Any,
    model: Any,
    messages: List[Dict[str, str]],
    temperature: float,
    max_new_tokens: int,
) -> str:
    import torch

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    model_device = next(model.parameters()).device
    inputs = tokenizer(text, return_tensors="pt")
    inputs = {k: v.to(model_device) for k, v in inputs.items()}
    input_len = int(inputs["input_ids"].shape[1])
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    gen_kw: Dict[str, Any] = dict(
        max_new_tokens=max_new_tokens,
        pad_token_id=pad_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    if temperature is not None and float(temperature) > 0:
        gen_kw["do_sample"] = True
        gen_kw["temperature"] = float(temperature)
    else:
        gen_kw["do_sample"] = False
    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kw)
    new_ids = outputs[0, input_len:]
    return tokenizer.decode(new_ids, skip_special_tokens=True)


def mean_std(vals: List[float]) -> Tuple[Optional[float], Optional[float]]:
    if not vals:
        return None, None
    m = sum(vals) / len(vals)
    if len(vals) == 1:
        return m, 0.0
    var = sum((x - m) ** 2 for x in vals) / (len(vals) - 1)
    return m, var**0.5


def _collect_results_paths(paths: Dict[str, Any], args: Any) -> List[str]:
    if getattr(args, "results_json_cli", None):
        return [_abs(p) for p in args.results_json_cli]
    rlist = paths.get("results_jsons")
    if rlist:
        return [_abs(p) for p in rlist]
    single = paths.get("results_json")
    if single:
        return [_abs(single)]
    raise ValueError(
        "请在配置中设置 paths.results_jsons 或 paths.results_json，"
        "或使用 --results-json（可多次）"
    )


def _validate_alignment(test_rows: List[Dict], results: Dict[str, Any], path: str) -> None:
    preds: List[str] = results.get("predictions") or []
    refs_in_results: List[str] = results.get("references") or []
    if len(preds) != len(test_rows):
        raise ValueError(
            f"{path}: test_jsonl={len(test_rows)} vs predictions={len(preds)}"
        )
    if refs_in_results and len(refs_in_results) != len(test_rows):
        raise ValueError(
            f"{path}: test_jsonl={len(test_rows)} vs references={len(refs_in_results)}"
        )
    rag_ctx = results.get("rag_contexts")
    if rag_ctx is not None and len(rag_ctx) != len(preds):
        raise ValueError(
            f"{path}: predictions={len(preds)} vs rag_contexts={len(rag_ctx)}"
        )


def judge_single_results_file(
    test_rows: List[Dict[str, Any]],
    results_path: str,
    results: Dict[str, Any],
    n: int,
    completer: Optional[Callable[[List[Dict[str, str]]], str]],
    judge_backend: str,
    judge_model: str,
    base_url: Optional[str],
    temperature: float,
    max_tokens: int,
    delay: float,
    jsonl_path: str,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    preds: List[str] = results.get("predictions") or []
    rag_ctx: Optional[List[str]] = results.get("rag_contexts")
    scores_c: List[float] = []
    scores_m: List[float] = []
    scores_f: List[float] = []
    scores_l: List[float] = []
    penalties_h: List[float] = []
    errors = 0
    samples: List[Dict[str, Any]] = []

    if completer is None:
        st = (
            "local_model_not_configured"
            if judge_backend == "local"
            else "api_not_configured"
        )
        return (
            {
                "status": st,
                "backend": judge_backend,
                "results_json": results_path,
                "experiment_name": results.get("experiment_name"),
                "num_evaluated": 0,
                "errors": 0,
                "means": None,
                "std": None,
                "per_sample_jsonl": None,
            },
            [],
        )

    with open(jsonl_path, "w", encoding="utf-8") as outf:
        for i in range(n):
            row = test_rows[i]
            q = row.get("question", "")
            # RAG 评测优先用该次推理实际注入的 context，避免错判 faithfulness
            c = (rag_ctx[i] if rag_ctx is not None else row.get("context", "")) or ""
            ra = row.get("answer", "")
            pred = preds[i]
            user_msg = build_user_message(q, c, ra, pred)
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ]
            rec: Dict[str, Any] = {
                "index": i,
                "experiment_name": results.get("experiment_name"),
                "source_results_json": results_path,
            }
            try:
                raw = completer(messages)
                rec["raw_response"] = raw
                parsed = _normalize_judge_payload(parse_judge_json(raw))
                rec["correctness"] = _int_in_range(parsed, "correctness", 1, 5)
                rec["completeness"] = _int_in_range(parsed, "completeness", 1, 5)
                rec["faithfulness"] = _int_in_range(parsed, "faithfulness", 1, 5)
                rec["legal_soundness"] = _int_in_range(parsed, "legal_soundness", 1, 5)
                rec["hallucination_penalty"] = _int_in_range(
                    parsed, "hallucination_penalty", 0, 4
                )
                rec["correctness_reason"] = parsed.get("correctness_reason", "")
                rec["completeness_reason"] = parsed.get("completeness_reason", "")
                rec["faithfulness_reason"] = parsed.get("faithfulness_reason", "")
                rec["legal_soundness_reason"] = parsed.get("legal_soundness_reason", "")
                rec["hallucination_penalty_reason"] = parsed.get(
                    "hallucination_penalty_reason", ""
                )
                rec["composite_score"] = round(
                    _composite_score_from_parts(
                        float(rec["correctness"]),
                        float(rec["completeness"]),
                        float(rec["faithfulness"]),
                        float(rec["legal_soundness"]),
                        float(rec["hallucination_penalty"]),
                    ),
                    4,
                )
                scores_c.append(float(rec["correctness"]))
                scores_m.append(float(rec["completeness"]))
                scores_f.append(float(rec["faithfulness"]))
                scores_l.append(float(rec["legal_soundness"]))
                penalties_h.append(float(rec["hallucination_penalty"]))
            except (urllib.error.HTTPError, urllib.error.URLError) as e:
                rec["error"] = f"http: {e}"
                errors += 1
            except (json.JSONDecodeError, KeyError, ValueError, TypeError) as e:
                rec["error"] = f"parse: {e}"
                errors += 1
            except Exception as e:
                rec["error"] = f"judge: {type(e).__name__}: {e}"
                errors += 1

            samples.append(rec)
            outf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            outf.flush()
            if delay > 0 and i + 1 < n:
                time.sleep(delay)

    mc, sc = mean_std(scores_c)
    mm, sm = mean_std(scores_m)
    mf, sf = mean_std(scores_f)
    ml, sl = mean_std(scores_l)
    mh, sh = mean_std(penalties_h)

    summary = {
        "status": "ok",
        "backend": judge_backend,
        "results_json": results_path,
        "experiment_name": results.get("experiment_name"),
        "model": judge_model,
        "base_url": base_url,
        "num_evaluated": n,
        "errors": errors,
        "means": {
            "correctness": round(mc, 4) if mc is not None else None,
            "completeness": round(mm, 4) if mm is not None else None,
            "faithfulness": round(mf, 4) if mf is not None else None,
            "legal_soundness": round(ml, 4) if ml is not None else None,
            "hallucination_penalty": round(mh, 4) if mh is not None else None,
            "composite_score": (
                round(_composite_score_from_parts(mc, mm, mf, ml, mh), 4)
                if None not in (mc, mm, mf, ml, mh)
                else None
            ),
        },
        "std": {
            "correctness": round(sc, 4) if sc is not None else None,
            "completeness": round(sm, 4) if sm is not None else None,
            "faithfulness": round(sf, 4) if sf is not None else None,
            "legal_soundness": round(sl, 4) if sl is not None else None,
            "hallucination_penalty": round(sh, 4) if sh is not None else None,
        },
        "per_sample_jsonl": jsonl_path,
    }
    return summary, samples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config",
        default=os.path.join(_PROJECT_ROOT, "configs", "evals", "lm_judge_config.yaml"),
    )
    ap.add_argument(
        "--results-json",
        action="append",
        dest="results_json_cli",
        default=None,
        help="可多次指定，覆盖配置中的 results 列表",
    )
    ap.add_argument("--dry-run", action="store_true", help="只展示第一条 User 内容后退出")
    ap.add_argument(
        "--backend",
        choices=["http", "local"],
        default=None,
        help="覆盖配置：http=OpenAI 兼容 API，local=本机 transformers 模型",
    )
    ap.add_argument(
        "--local-model-path",
        default=None,
        help="覆盖 local.model_path（Hub id 或本机目录）",
    )
    ap.add_argument(
        "--merge-into-existing",
        action="store_true",
        help="写入 merged_json 时与已有文件合并 experiments（同 paths.merge_into_existing）",
    )
    args = ap.parse_args()

    cfg_path = _abs(args.config)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    backend = (cfg.get("backend") or "http").strip().lower()
    if args.backend:
        backend = args.backend.strip().lower()

    local_cfg: Dict[str, Any] = dict(cfg.get("local") or {})
    if args.local_model_path:
        local_cfg["model_path"] = args.local_model_path.strip()

    api = cfg.get("api") or {}
    base_url, api_key, api_provider = _resolve_http_api_settings(api)
    model = (api.get("model") or "gpt-4o-mini").strip()
    response_format_type = (api.get("response_format") or "none").strip().lower()

    paths = cfg.get("paths") or {}
    test_path = _abs(paths.get("test_jsonl", ""))
    out_dir = _abs(paths.get("output_dir", "supplementary_materials/experiments/reports/lm_judge"))
    merged_path = paths.get("merged_json")
    if merged_path:
        merged_path = _abs(merged_path)
    else:
        merged_path = os.path.join(out_dir, "lm_judge_merged.json")

    opt = cfg.get("options") or {}
    temperature = float(opt.get("temperature", 0.1))
    max_tokens = int(opt.get("max_tokens", 900))
    limit = opt.get("limit_samples")
    delay = float(opt.get("delay_seconds", 0.3))
    req_timeout = int(opt.get("request_timeout_seconds", api.get("request_timeout_seconds", 120)))
    merge_into_existing = bool(
        paths.get("merge_into_existing")
        or opt.get("merge_into_existing")
        or getattr(args, "merge_into_existing", False)
    )

    results_paths = _collect_results_paths(paths, args)

    if not test_path or not os.path.isfile(test_path):
        raise FileNotFoundError(f"test_jsonl 不存在: {test_path}")

    skip_missing = bool(paths.get("skip_missing_results") or opt.get("skip_missing_results"))
    skipped_missing: List[str] = []
    if skip_missing:
        kept: List[str] = []
        for rp in results_paths:
            if os.path.isfile(rp):
                kept.append(rp)
            else:
                skipped_missing.append(rp)
                print(f"⚠ 跳过不存在的 results_json: {rp}", flush=True)
        results_paths = kept
    else:
        for rp in results_paths:
            if not os.path.isfile(rp):
                raise FileNotFoundError(f"results_json 不存在: {rp}")

    if not results_paths:
        raise FileNotFoundError(
            "没有可评测的 results_json（列表为空或 skip_missing_results 下全部缺失）"
        )

    test_rows = load_test_rows(test_path)
    n = len(test_rows)
    if limit is not None:
        n = min(int(limit), n)

    os.makedirs(out_dir, exist_ok=True)

    if args.dry_run:
        rp0 = results_paths[0]
        results0 = load_results(rp0)
        _validate_alignment(test_rows, results0, rp0)
        preds0 = results0.get("predictions") or []
        r0 = test_rows[0]
        u = build_user_message(
            r0.get("question", ""),
            r0.get("context", ""),
            r0.get("answer", ""),
            preds0[0],
        )
        print(f"=== DRY RUN: {rp0} 第一条 ===\n")
        print(u[:8000])
        if len(u) > 8000:
            print("\n... [truncated]")
        return

    completer: Optional[Callable[[List[Dict[str, str]]], str]] = None
    judge_model = model
    base_url_summary: Optional[str] = None

    if backend == "local":
        mp = (local_cfg.get("model_path") or "").strip()
        judge_model = mp or model
        if mp:
            print(f"加载本地 Judge 模型: {resolve_local_model_path(mp)} …", flush=True)
            tok, mod = load_local_judge(local_cfg)

            def _local_complete(msgs: List[Dict[str, str]]) -> str:
                return local_chat_complete(tok, mod, msgs, temperature, max_tokens)

            completer = _local_complete
    elif backend == "http":
        if base_url and api_key:
            base_url_summary = base_url

            def _http_complete(msgs: List[Dict[str, str]]) -> str:
                return openai_chat_complete(
                    base_url,
                    api_key,
                    model,
                    msgs,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format_type=response_format_type,
                    timeout=req_timeout,
                )

            completer = _http_complete
    else:
        raise ValueError(f"未知 backend: {backend}，请使用 http 或 local")

    judge_ready = completer is not None

    merged_status = "ok" if judge_ready else (
        "local_model_not_configured" if backend == "local" else "api_not_configured"
    )
    merged: Dict[str, Any] = {
        "status": merged_status,
        "backend": backend,
        "api_provider": api_provider if backend == "http" else None,
        "test_jsonl": test_path,
        "judge_model": judge_model,
        "base_url": base_url_summary,
        "num_samples_per_run": n,
        "results_files": results_paths,
        "skipped_missing_results": skipped_missing,
        "experiments": {},
    }
    if not judge_ready:
        if backend == "local":
            merged["message"] = (
                "backend: local 时请填写 local.model_path（HuggingFace 模型 id 或本机权重目录），"
                "或使用 --local-model-path"
            )
        else:
            merged["message"] = (
                "请在 lm_judge_config.yaml 填写 api.base_url 与 api.api_key，"
                "或设置 LM_JUDGE_API_KEY；DeepInfra 也支持设置 DEEPINFRA_TOKEN；"
                "亦可设 backend: local 使用本机 Qwen"
            )

    for results_path in results_paths:
        results = load_results(results_path)
        _validate_alignment(test_rows, results, results_path)
        out_stem = _lm_judge_output_stem(results_path)
        jsonl_path = os.path.join(out_dir, f"{out_stem}_lm_judge.jsonl")
        summary_path = os.path.join(out_dir, f"{out_stem}_lm_judge_summary.json")

        summary, samples = judge_single_results_file(
            test_rows,
            results_path,
            results,
            n,
            completer,
            backend,
            judge_model,
            base_url_summary,
            temperature,
            max_tokens,
            delay,
            jsonl_path,
        )

        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        merged["experiments"][out_stem] = {
            "experiment_name": results.get("experiment_name"),
            "results_json": results_path,
            "summary": summary,
            "per_sample": samples,
            "per_sample_jsonl": summary.get("per_sample_jsonl"),
            "per_experiment_summary_json": summary_path,
        }

    if merge_into_existing and os.path.isfile(merged_path):
        try:
            with open(merged_path, "r", encoding="utf-8") as f:
                prev = json.load(f)
        except (json.JSONDecodeError, OSError):
            prev = {}
        if isinstance(prev, dict):
            prev_exp = prev.get("experiments")
            if isinstance(prev_exp, dict):
                merged["experiments"] = {**prev_exp, **merged["experiments"]}
            prev_rf = prev.get("results_files") or []
            if isinstance(prev_rf, list):
                merged["results_files"] = list(
                    dict.fromkeys([str(x) for x in prev_rf] + results_paths)
                )
            prev_sk = prev.get("skipped_missing_results") or []
            cur_sk = merged.get("skipped_missing_results") or []
            if isinstance(prev_sk, list):
                merged["skipped_missing_results"] = list(
                    dict.fromkeys([str(x) for x in prev_sk] + [str(x) for x in cur_sk])
                )
            prev_test = prev.get("test_jsonl")
            if prev_test and prev_test != test_path:
                print(
                    f"⚠ merge_into_existing: 已有 merged 的 test_jsonl 与本次不同:\n"
                    f"   已有: {prev_test}\n   本次: {test_path}",
                    flush=True,
                )

    with open(merged_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)

    print(json.dumps(merged, ensure_ascii=False, indent=2)[:12000])
    if len(json.dumps(merged)) > 12000:
        print("\n... [merged 输出已截断打印，完整见文件]")
    print(f"\n合并 JSON: {merged_path}")


if __name__ == "__main__":
    main()
