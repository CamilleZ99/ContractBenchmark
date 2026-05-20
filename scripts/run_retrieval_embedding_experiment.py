"""
闭集 dense 检索：索引池为 corpus_jsonl 中去重后的全部 context；用 (question, context) 做对比学习微调。

split_mode explicit（默认配置）：
  - 训练对仅来自 train_jsonl；
  - MRR/Hit 仅在 eval_jsonl 的 question 上计算；
  - 索引池仍为 corpus_jsonl（全量），保证 eval 的 gold context 在池中。

split_mode random：只读 corpus_jsonl，按 train_ratio 随机划分训练/评测（旧行为）。

每次运行只处理 --model 指定的一个键。

评测可选两阶段：双塔全库 dense 指标 + 双塔先取 retrieve_top_k（默认 10）再用
BAAI/bge-reranker-v2-m3 CrossEncoder 重排后的 MRR/Hit（final_top_k 默认 3 为下游截断条数，指标在重排后的 K 内计算）。

用法:
  python scripts/run_retrieval_embedding_experiment.py --config configs/evals/retrieval_embedding_experiment.yaml --model e5-base
  python scripts/run_retrieval_embedding_experiment.py --config configs/evals/retrieval_embedding_experiment.yaml --model e5-base --quick
  python scripts/run_retrieval_embedding_experiment.py ... --skip-reranker   # 跳过 reranker 下载/推理
  python scripts/run_retrieval_embedding_experiment.py ... --base-only      # 仅基座评测，不微调；结果写入 metrics_*_base_only.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


def _exception_chain_text(exc: BaseException, depth: int = 0) -> str:
    parts = [repr(exc)]
    if depth >= 10:
        return " ".join(parts)
    nxt = getattr(exc, "__cause__", None) or getattr(exc, "__context__", None)
    if nxt is not None and nxt is not exc:
        parts.append(_exception_chain_text(nxt, depth + 1))
    return " ".join(parts)


def _raise_torch_stack_hint_if_needed(exc: BaseException) -> None:
    """torch / torchvision / transformers 链上常见版本错配。"""
    blob = _exception_chain_text(exc).lower()
    if "torchvision::nms" in blob or "nms does not exist" in blob:
        raise SystemExit(
            "导入 transformers / sentence-transformers 失败：多为 **torch 与 torchvision 版本不一致**（例如只升级了 torch）。\n"
            "请用**同一** PyTorch 官方源成对安装，例如 CUDA 12.4：\n"
            "  pip install -U torch torchvision --index-url https://download.pytorch.org/whl/cu124\n"
            "（CUDA 12.1 将 cu124 改为 cu121；CPU 用 https://download.pytorch.org/whl/cpu）\n"
            f"原始异常链: {exc!r}"
        ) from exc


def _abs(p: str) -> str:
    if os.path.isabs(p):
        return os.path.normpath(p)
    return os.path.normpath(os.path.join(_PROJECT_ROOT, p))


def load_rows(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def compute_retrieval_metrics(
    query_embs: np.ndarray,
    doc_embs: np.ndarray,
    gold_doc_ids: Sequence[int],
    top_k_ranks: Sequence[int],
) -> Dict[str, Any]:
    sims = query_embs @ doc_embs.T
    ranks: List[int] = []
    reciprocal: List[float] = []
    for i, gid in enumerate(gold_doc_ids):
        row = sims[i]
        order = np.argsort(-row)
        pos = int(np.where(order == gid)[0][0]) + 1
        ranks.append(pos)
        reciprocal.append(1.0 / pos)
    ranks_arr = np.array(ranks, dtype=np.int32)
    out: Dict[str, Any] = {
        "mrr": float(np.mean(reciprocal)),
        "mean_rank": float(np.mean(ranks_arr)),
        "median_rank": float(np.median(ranks_arr)),
        "num_queries": len(gold_doc_ids),
    }
    for k in top_k_ranks:
        out[f"hit_at_{k}"] = float(np.mean(ranks_arr <= k))
    return out


def compute_rerank_pipeline_metrics(
    query_embs: np.ndarray,
    doc_embs: np.ndarray,
    gold_doc_ids: Sequence[int],
    eval_queries: Sequence[str],
    documents: Sequence[str],
    cross_encoder: Any,
    retrieve_k: int,
    final_k: int,
    predict_batch_size: int,
    top_k_ranks: Sequence[int],
) -> Dict[str, Any]:
    """
    第一阶段：双塔余弦，取每 query 的 top retrieve_k 个 doc_id。
    第二阶段：CrossEncoder 对该 K 个 (query, passage) 打分，按分数重排。
    金标若不在第一阶段 K 内：MRR 贡献为 0；rank 记为 n_docs+1，避免 hit@50 等把「未进 Top-K」误判为命中。
    """
    n_docs = len(documents)
    miss_rank = n_docs + 1
    k1 = max(1, min(int(retrieve_k), n_docs))
    ranks: List[int] = []
    reciprocal: List[float] = []
    in_bi_topk = 0

    nq = len(eval_queries)
    for i in range(nq):
        row = query_embs[i] @ doc_embs.T
        order = np.argsort(-row)[:k1]
        top_idx = [int(x) for x in order.tolist()]
        gid = int(gold_doc_ids[i])
        if gid not in top_idx:
            ranks.append(miss_rank)
            reciprocal.append(0.0)
            continue
        in_bi_topk += 1
        q = eval_queries[i]
        pairs = [[q, documents[j]] for j in top_idx]
        scores = cross_encoder.predict(
            pairs,
            batch_size=max(1, int(predict_batch_size)),
            show_progress_bar=False,
        )
        scores = np.asarray(scores, dtype=np.float64).reshape(-1)
        perm = np.argsort(-scores)
        ranked_ids = [top_idx[int(p)] for p in perm]
        pos = ranked_ids.index(gid) + 1
        ranks.append(pos)
        reciprocal.append(1.0 / pos)

    ranks_arr = np.array(ranks, dtype=np.int32)
    ks = sorted({int(x) for x in top_k_ranks if int(x) >= 1})
    out: Dict[str, Any] = {
        "mrr": float(np.mean(reciprocal)),
        "mean_rank": float(np.mean(ranks_arr)),
        "median_rank": float(np.median(ranks_arr)),
        "num_queries": nq,
        "gold_in_retrieve_top_k": float(in_bi_topk) / float(nq) if nq else 0.0,
        "retrieve_top_k": k1,
        "final_top_k": int(final_k),
    }
    for j in ks:
        out[f"hit_at_{j}"] = float(np.mean(ranks_arr <= j))
    return out


def _prefix_queries(texts: List[str], encoding: str) -> List[str]:
    enc = (encoding or "plain").lower().strip()
    if enc == "bge":
        p = "Represent this sentence for searching relevant passages: "
        return [p + t for t in texts]
    if enc == "e5":
        return ["query: " + t for t in texts]
    if enc == "instructor_prefix":
        p = "Represent the meaning of the legal question for retrieving contract clauses: "
        return [p + t for t in texts]
    return list(texts)


def _prefix_passages(texts: List[str], encoding: str) -> List[str]:
    enc = (encoding or "plain").lower().strip()
    if enc == "e5":
        return ["passage: " + t for t in texts]
    if enc == "instructor_prefix":
        p = "Represent the contract clause text for retrieval: "
        return [p + t for t in texts]
    return list(texts)


def encode_texts(
    model: Any,
    texts: List[str],
    *,
    is_query: bool,
    encoding: str,
    batch_size: int,
    device: Optional[str] = None,
) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    if not isinstance(model, SentenceTransformer):
        raise TypeError("encode_texts expects SentenceTransformer")

    if is_query:
        to_encode = _prefix_queries(texts, encoding)
    else:
        to_encode = _prefix_passages(texts, encoding)

    kw: Dict[str, Any] = dict(
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > 500,
    )
    if device:
        kw["device"] = device
    embs = model.encode(to_encode, **kw)
    return np.asarray(embs, dtype=np.float32)


def train_mnrl(
    model: Any,
    train_queries: List[str],
    train_docs: List[str],
    out_dir: str,
    encoding: str,
    train_cfg: Dict[str, Any],
) -> None:
    from sentence_transformers import InputExample, losses
    from torch.utils.data import DataLoader

    q_enc = _prefix_queries(train_queries, encoding)
    d_enc = _prefix_passages(train_docs, encoding)
    examples: List[Any] = []
    for q, d in zip(q_enc, d_enc):
        if not (q.strip() and d.strip()):
            continue
        examples.append(InputExample(texts=[q, d]))

    if not examples:
        raise ValueError("无有效训练对")

    batch_size = int(train_cfg.get("batch_size", 8))
    loader = DataLoader(examples, shuffle=True, batch_size=batch_size)
    loss = losses.MultipleNegativesRankingLoss(model)
    steps_per_epoch = max(1, len(loader))
    epochs = int(train_cfg.get("epochs", 2))
    warmup = max(1, int(steps_per_epoch * epochs * float(train_cfg.get("warmup_ratio", 0.06))))

    model.fit(
        train_objectives=[(loader, loss)],
        epochs=epochs,
        warmup_steps=warmup,
        optimizer_params={"lr": float(train_cfg.get("learning_rate", 2e-5))},
        use_amp=bool(train_cfg.get("amp", True)),
        show_progress_bar=bool(train_cfg.get("show_progress_bar", True)),
        output_path=out_dir,
    )


def load_sentence_transformer(model_id: str) -> Any:
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as e:
        _raise_torch_stack_hint_if_needed(e)
        raise

    kwargs: Dict[str, Any] = {}
    lower = model_id.lower()
    if "jina" in lower:
        kwargs["trust_remote_code"] = True
    try:
        return SentenceTransformer(model_id, **kwargs)
    except ValueError as e:
        msg = str(e)
        if "torch.load" in msg or "2.6" in msg or "CVE-2025-32434" in msg or "safetensors" in msg.lower():
            raise SystemExit(
                "加载 SentenceTransformer 失败：当前 transformers 要求 PyTorch >= 2.6 才能用 torch.load 加载部分权重（CVE-2025-32434）。\n"
                "可选解决办法：\n"
                "  1) 升级 PyTorch（推荐）：pip install -U 'torch>=2.6' --index-url https://download.pytorch.org/whl/cu124\n"
                "     （按本机 CUDA 改为 cu121 / cu118；CPU 用 https://download.pytorch.org/whl/cpu）\n"
                "  2) 若该模型仓库仅有 safetensors 权重，确保已拉取最新文件（无 .bin 旧权重时通常可绕开）。\n"
                f"原始错误: {e}"
            ) from e
        raise


def load_cross_encoder(model_id: str) -> Any:
    try:
        from sentence_transformers import CrossEncoder
    except Exception as e:
        _raise_torch_stack_hint_if_needed(e)
        raise

    try:
        return CrossEncoder(model_id)
    except ValueError as e:
        msg = str(e)
        if "torch.load" in msg or "2.6" in msg or "CVE-2025-32434" in msg or "safetensors" in msg.lower():
            raise SystemExit(
                "加载 CrossEncoder 失败：请先将 PyTorch 升级到 >= 2.6（与 SentenceTransformer 加载相同要求）。\n"
                f"原始错误: {e}"
            ) from e
        raise


def context_to_doc_id(documents: List[str], ctx_to_id: Dict[str, int], context: str) -> int:
    ctx = (context or "").strip()
    if ctx not in ctx_to_id:
        raise KeyError("gold context 不在索引池中，请检查 corpus_jsonl 是否包含 eval 的 context")
    return ctx_to_id[ctx]


def build_corpus_index(rows: Sequence[Dict[str, Any]]) -> Tuple[List[str], Dict[str, int]]:
    """全库去重 context -> documents 与 string->id。"""
    ctx_to_id: Dict[str, int] = {}
    documents: List[str] = []
    for row in rows:
        ctx = (row.get("context") or "").strip()
        if ctx and ctx not in ctx_to_id:
            ctx_to_id[ctx] = len(documents)
            documents.append(ctx)
    return documents, ctx_to_id


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config",
        default=os.path.join(_PROJECT_ROOT, "configs", "evals", "retrieval_embedding_experiment.yaml"),
    )
    ap.add_argument(
        "--model",
        required=True,
        help="registered_models 中的键，例如 bge-large-en、e5-base",
    )
    ap.add_argument("--quick", action="store_true", help="子样本 + 更小 batch/1 epoch")
    ap.add_argument(
        "--skip-reranker",
        action="store_true",
        help="不加载 BGE reranker，不计算两阶段 rerank 指标",
    )
    ap.add_argument(
        "--base-only",
        action="store_true",
        help="不微调：仅评测 HuggingFace 基座 embedding；输出 metrics_<model>_base_only.json（含 dense 与 rerank 对比）",
    )
    ap.add_argument(
        "--encode-on-cpu",
        action="store_true",
        help="编码阶段强制用 CPU（慢，可规避长 passage + Jina 等模型的 GPU OOM）",
    )
    ap.add_argument(
        "--encode-passage-bs",
        type=int,
        default=None,
        help="覆盖 passage 编码 batch size（默认见 YAML encode_batch_size_passages）",
    )
    args = ap.parse_args()

    default_cfg = os.path.join(_PROJECT_ROOT, "configs", "evals", "retrieval_embedding_experiment.yaml")
    raw_cfg = getattr(args, "config", None)
    if raw_cfg is None or (isinstance(raw_cfg, str) and not raw_cfg.strip()):
        cfg_path = os.path.normpath(default_cfg)
    else:
        cfg_path = _abs(raw_cfg.strip())

    if os.path.isdir(cfg_path):
        raise SystemExit(
            f"配置路径指向了目录而非 YAML 文件: {cfg_path}\n"
            "通常是因为未设置变量，例如写了 --config \"$CFG\" 但 $CFG 为空。\n"
            "请使用完整路径，例如:\n"
            "  --config configs/evals/retrieval_embedding_experiment.yaml\n"
            "或先: export CFG=configs/evals/retrieval_embedding_experiment.yaml"
        )
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f"配置文件不存在: {cfg_path}")

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    reg: Dict[str, Any] = dict(cfg.get("registered_models") or {})
    key = (args.model or "").strip()
    if key not in reg:
        known = ", ".join(sorted(reg.keys()))
        raise SystemExit(f"未知 --model {key!r}。已注册: {known}")

    spec = reg[key]
    model_id = str(spec["model_id"])
    encoding = str(spec.get("encoding") or "plain")

    jsonl_path = _abs(cfg["corpus_jsonl"])
    out_root = _abs(cfg["output_dir"])
    seed = int(cfg.get("seed", 42))
    train_ratio = float(cfg.get("train_ratio", 0.9))
    split_mode = (cfg.get("split_mode") or "random").strip().lower()
    train_jsonl = cfg.get("train_jsonl")
    eval_jsonl = cfg.get("eval_jsonl")
    train_cfg = dict(cfg.get("training") or {})
    encode_bs = int(train_cfg.get("encode_batch_size", 32))
    eval_cfg = dict(cfg.get("evaluation") or {})
    top_k_ranks = [int(x) for x in (eval_cfg.get("top_k_ranks") or [1, 3, 5, 10, 50])]
    quick_cfg = dict(cfg.get("quick") or {})
    rerank_cfg = dict(cfg.get("reranker") or {})
    rerank_enabled = bool(rerank_cfg.get("enabled", True)) and not bool(args.skip_reranker)
    rerank_model_id = str(rerank_cfg.get("model_id") or "BAAI/bge-reranker-v2-m3")
    retrieve_top_k = int(rerank_cfg.get("retrieve_top_k", 10))
    final_top_k = int(rerank_cfg.get("final_top_k", 3))
    rerank_predict_bs = int(rerank_cfg.get("predict_batch_size", 16))

    use_explicit = split_mode == "explicit" or (
        train_jsonl and eval_jsonl and str(train_jsonl).strip() and str(eval_jsonl).strip()
    )
    if split_mode == "explicit" and (not train_jsonl or not str(train_jsonl).strip() or not eval_jsonl or not str(eval_jsonl).strip()):
        raise SystemExit("split_mode 为 explicit 时必须配置 train_jsonl 与 eval_jsonl")

    if use_explicit:
        corpus_rows = load_rows(jsonl_path)
        documents, ctx_to_id = build_corpus_index(corpus_rows)
        if args.base_only:
            train_rows: List[Dict[str, Any]] = []
            train_queries: List[str] = []
            train_docs: List[str] = []
        else:
            train_rows = load_rows(_abs(str(train_jsonl)))
            train_queries = [(r.get("question") or "").strip() for r in train_rows]
            train_docs = [(r.get("context") or "").strip() for r in train_rows]

        eval_rows = load_rows(_abs(str(eval_jsonl)))
        if args.quick:
            if not args.base_only:
                max_tr = int(quick_cfg.get("max_train_rows", 800))
                train_rows = train_rows[:max_tr]
                train_queries = [(r.get("question") or "").strip() for r in train_rows]
                train_docs = [(r.get("context") or "").strip() for r in train_rows]
            max_ev = int(quick_cfg.get("max_eval_rows", 80))
            eval_rows = eval_rows[:max_ev]
            train_cfg["epochs"] = int(quick_cfg.get("epochs", 1))
            train_cfg["batch_size"] = int(
                quick_cfg.get("batch_size", train_cfg.get("batch_size", 8))
            )
            encode_bs = int(quick_cfg.get("encode_batch_size", encode_bs))

        eval_queries = [(r.get("question") or "").strip() for r in eval_rows]
        eval_gold = [context_to_doc_id(documents, ctx_to_id, r.get("context", "")) for r in eval_rows]

        manifest_split = {
            "split_mode": "explicit",
            "corpus_jsonl": jsonl_path,
            "train_jsonl": _abs(str(train_jsonl)),
            "eval_jsonl": _abs(str(eval_jsonl)),
            "num_train_rows": len(train_rows),
            "num_eval_rows": len(eval_rows),
            "num_corpus_rows": len(corpus_rows),
            "base_only": bool(args.base_only),
        }
        train_ratio_effective = None
    else:
        rows = load_rows(jsonl_path)
        if args.quick:
            max_rows = int(quick_cfg.get("max_rows", 800))
            rows = rows[:max_rows]
            train_cfg["epochs"] = int(quick_cfg.get("epochs", 1))
            train_cfg["batch_size"] = int(
                quick_cfg.get("batch_size", train_cfg.get("batch_size", 8))
            )
            encode_bs = int(quick_cfg.get("encode_batch_size", encode_bs))

        documents, ctx_to_id = build_corpus_index(rows)
        row_doc_ids = [context_to_doc_id(documents, ctx_to_id, r.get("context", "")) for r in rows]
        questions = [(row.get("question") or "").strip() for row in rows]

        rng = random.Random(seed)
        indices = list(range(len(rows)))
        rng.shuffle(indices)
        n_train = int(len(indices) * train_ratio)
        train_idx = set(indices[:n_train])
        eval_idx = [i for i in indices[n_train:]]

        train_queries = [questions[i] for i in sorted(train_idx)]
        train_docs = [(rows[i].get("context") or "").strip() for i in sorted(train_idx)]

        eval_queries = [questions[i] for i in eval_idx]
        eval_gold = [row_doc_ids[i] for i in eval_idx]

        if args.base_only:
            train_queries = []
            train_docs = []

        manifest_split = {
            "split_mode": "random",
            "corpus_jsonl": jsonl_path,
            "train_ratio": train_ratio,
            "num_corpus_rows": len(rows),
            "base_only": bool(args.base_only),
        }
        train_ratio_effective = train_ratio

    if args.quick:
        q_tb = int(quick_cfg.get("encode_batch_size_queries", quick_cfg.get("encode_batch_size", encode_bs)))
        p_tb = int(quick_cfg.get("encode_batch_size_passages", min(8, q_tb)))
        train_cfg["encode_batch_size_queries"] = q_tb
        train_cfg["encode_batch_size_passages"] = p_tb

    train_fit_keys_skip = {
        "encode_batch_size",
        "encode_batch_size_queries",
        "encode_batch_size_passages",
        "encode_device",
    }
    train_fit_cfg = {k: v for k, v in train_cfg.items() if k not in train_fit_keys_skip}

    encode_bs_q = int(
        spec.get("encode_batch_size_queries", train_cfg.get("encode_batch_size_queries", encode_bs))
    )
    encode_bs_d = int(
        spec.get(
            "encode_batch_size_passages",
            train_cfg.get("encode_batch_size_passages", min(encode_bs, 8)),
        )
    )
    if getattr(args, "encode_passage_bs", None):
        encode_bs_d = max(1, int(args.encode_passage_bs))

    enc_raw = spec.get("encode_device")
    if enc_raw is None:
        enc_raw = eval_cfg.get("encode_device", train_cfg.get("encode_device"))
    encode_device: Optional[str] = None
    if getattr(args, "encode_on_cpu", False):
        encode_device = "cpu"
    elif enc_raw is not None and str(enc_raw).strip().lower() not in ("", "none", "null", "default"):
        encode_device = str(enc_raw).strip().lower()

    print(
        f"编码设置: query_batch={encode_bs_q}, passage_batch={encode_bs_d}, device={encode_device or 'auto'}",
        flush=True,
    )
    os.makedirs(out_root, exist_ok=True)
    safe_key = "".join(c if c.isalnum() or c in "-_" else "_" for c in key)
    model_out = os.path.join(out_root, f"finetuned_{safe_key}")

    base = load_sentence_transformer(model_id)

    base_q = encode_texts(
        base,
        eval_queries,
        is_query=True,
        encoding=encoding,
        batch_size=encode_bs_q,
        device=encode_device,
    )
    try:
        import torch

        if torch.cuda.is_available() and encode_device != "cpu":
            torch.cuda.empty_cache()
    except ImportError:
        pass
    base_d = encode_texts(
        base,
        documents,
        is_query=False,
        encoding=encoding,
        batch_size=encode_bs_d,
        device=encode_device,
    )
    metrics_base = compute_retrieval_metrics(base_q, base_d, eval_gold, top_k_ranks)

    metrics_ft: Optional[Dict[str, Any]] = None
    ft_q = None
    ft_d = None
    if not args.base_only:
        train_mnrl(base, train_queries, train_docs, model_out, encoding, train_fit_cfg)

        from sentence_transformers import SentenceTransformer

        ft_kw: Dict[str, Any] = {}
        if "jina" in model_id.lower():
            ft_kw["trust_remote_code"] = True
        ft = SentenceTransformer(model_out, **ft_kw)
        ft_q = encode_texts(
            ft, eval_queries, is_query=True, encoding=encoding, batch_size=encode_bs_q, device=encode_device
        )
        try:
            import torch

            if torch.cuda.is_available() and encode_device != "cpu":
                torch.cuda.empty_cache()
        except ImportError:
            pass
        ft_d = encode_texts(
            ft, documents, is_query=False, encoding=encoding, batch_size=encode_bs_d, device=encode_device
        )
        metrics_ft = compute_retrieval_metrics(ft_q, ft_d, eval_gold, top_k_ranks)

    metrics_base_rerank: Optional[Dict[str, Any]] = None
    metrics_ft_rerank: Optional[Dict[str, Any]] = None
    if rerank_enabled:
        print(f"加载 CrossEncoder reranker: {rerank_model_id} …", flush=True)
        ce = load_cross_encoder(rerank_model_id)
        metrics_base_rerank = compute_rerank_pipeline_metrics(
            base_q,
            base_d,
            eval_gold,
            eval_queries,
            documents,
            ce,
            retrieve_top_k,
            final_top_k,
            rerank_predict_bs,
            top_k_ranks,
        )
        if not args.base_only and ft_q is not None and ft_d is not None:
            metrics_ft_rerank = compute_rerank_pipeline_metrics(
                ft_q,
                ft_d,
                eval_gold,
                eval_queries,
                documents,
                ce,
                retrieve_top_k,
                final_top_k,
                rerank_predict_bs,
                top_k_ranks,
            )

    manifest: Dict[str, Any] = {
        "model_key": key,
        "base_model_id": model_id,
        "encoding": encoding,
        "num_unique_contexts": len(documents),
        "train_pairs": len(train_queries),
        "eval_query_count": len(eval_queries),
        "seed": seed,
        "quick": bool(args.quick),
        "base_only": bool(args.base_only),
        "top_k_ranks": top_k_ranks,
        "encode_batch_size_queries": encode_bs_q,
        "encode_batch_size_passages": encode_bs_d,
        "encode_device": encode_device or "auto",
        "metrics_base": metrics_base,
        **manifest_split,
    }
    if args.base_only:
        manifest["evaluation_mode"] = "base_only"
        manifest["finetuned_path"] = None
        manifest["note"] = "metrics_base=双塔全库 dense；metrics_base_rerank=双塔Top-10后CrossEncoder（若未--skip-reranker）"
    else:
        manifest["finetuned_path"] = model_out
        manifest["metrics_finetuned"] = metrics_ft

    if rerank_enabled:
        manifest["reranker"] = {
            "model_id": rerank_model_id,
            "retrieve_top_k": retrieve_top_k,
            "final_top_k": final_top_k,
            "predict_batch_size": rerank_predict_bs,
        }
        manifest["metrics_base_rerank"] = metrics_base_rerank
        if not args.base_only and metrics_ft_rerank is not None:
            manifest["metrics_finetuned_rerank"] = metrics_ft_rerank
    else:
        manifest["reranker"] = {"enabled": False, "reason": "config disabled or --skip-reranker"}
    if train_ratio_effective is not None:
        manifest["train_ratio"] = train_ratio_effective

    out_stem = f"metrics_{safe_key}_base_only" if args.base_only else f"metrics_{safe_key}"
    out_json = os.path.join(out_root, f"{out_stem}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"\nWrote {out_json}")


if __name__ == "__main__":
    main()
