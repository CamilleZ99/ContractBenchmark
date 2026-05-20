"""
从 clauseqa JSONL 中**去重后的 context** 建索引，用 Jina embedding 按「问题 → 相似 passage」检索，
供 RAG 将 Top-K 条 context 拼进 prompt。

与 `clauseqa_retriever.py`（按 question 相似匹配整行）不同：本模块索引的是**全库唯一 context 文本**，
查询仍为当前问题的文本。默认模型 `jinaai/jina-embeddings-v2-base-en`（需 trust_remote_code）。

显存：合同类超长 context 在 GPU 上单条前向也可能 OOM。默认仅对**向量计算**做 `passage_max_chars`
截断（返回给 RAG 的仍是**完整**原文）；语料编码默认走 **CPU**（`encode_passages_on_cpu=True`），
查询句短，默认仍用 GPU（若可用）。
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def _load_unique_contexts(jsonl_path: str) -> List[str]:
    seen: Dict[str, None] = {}
    documents: List[str] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            ctx = (row.get("context") or "").strip()
            if not ctx or ctx in seen:
                continue
            seen[ctx] = None
            documents.append(ctx)
    if not documents:
        raise ValueError(f"未从语料库读取到有效 context: {jsonl_path}")
    return documents


class ClauseQAContextRetrieverJina:
    """
    对「全文件去重 context」做 Jina 向量索引；retrieve(question) 返回最相似的若干段 context。
    """

    def __init__(
        self,
        jsonl_path: str,
        model_id: str = "jinaai/jina-embeddings-v2-base-en",
        encode_batch_size: int = 4,
        encode_passages_on_cpu: bool = True,
        passage_max_chars: Optional[int] = 12288,
        encode_query_on_cpu: bool = False,
    ):
        self.jsonl_path = os.path.abspath(jsonl_path)
        self.model_id = model_id
        self.encode_batch_size = max(1, int(encode_batch_size))
        self.encode_passages_on_cpu = bool(encode_passages_on_cpu)
        self.passage_max_chars = passage_max_chars
        self.encode_query_on_cpu = bool(encode_query_on_cpu)

        self._documents = _load_unique_contexts(self.jsonl_path)

        from sentence_transformers import SentenceTransformer

        self._st_model = SentenceTransformer(self.model_id, trust_remote_code=True)
        print(
            f"📚 ClauseQA context 索引 (Jina): {len(self._documents)} 条唯一 context, "
            f"model={self.model_id}, file={self.jsonl_path}, "
            f"passage_device={'cpu' if self.encode_passages_on_cpu else 'cuda(auto)'}, "
            f"passage_max_chars={self.passage_max_chars!r}",
            flush=True,
        )
        self._emb_corpus = self._encode_passages(self._documents)

    def _truncate_for_encode(self, text: str) -> str:
        """仅用于算 embedding；`retrieve` 仍返回完整 context。"""
        m = self.passage_max_chars
        if m is None or m <= 0:
            return text
        if len(text) <= m:
            return text
        return text[:m]

    def _encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        """长 passage：可 CPU 编码 + 截断前若干字符，避免 GPU 注意力 OOM。"""
        dev = "cpu" if self.encode_passages_on_cpu else None
        # GPU 上长文本宁可 batch=1；CPU 上可略增大吞吐
        bs = 1 if not self.encode_passages_on_cpu else max(1, self.encode_batch_size)
        out: List[np.ndarray] = []
        truncated = [self._truncate_for_encode(t) for t in texts]
        n = len(truncated)
        for i in range(0, n, bs):
            chunk = truncated[i : i + bs]
            embs = self._st_model.encode(
                chunk,
                batch_size=bs,
                convert_to_numpy=True,
                show_progress_bar=n > bs,
                normalize_embeddings=True,
                device=dev,
            )
            out.append(np.asarray(embs, dtype=np.float32))
        return np.vstack(out)

    def _encode_query(self, query: str) -> np.ndarray:
        q_short = self._truncate_for_encode((query or "").strip())
        q_dev = "cpu" if self.encode_query_on_cpu else None
        qe = self._st_model.encode(
            [q_short],
            batch_size=1,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True,
            device=q_dev,
        )[0]
        return np.asarray(qe, dtype=np.float32)

    def retrieve(
        self,
        query_question: str,
        top_k: int = 3,
        skip_exact_question: bool = False,
    ) -> List[Tuple[str, float, str]]:
        """
        返回 [(context, score, label), ...] 按相似度降序，长度不超过 top_k。
        label 固定为 \"[context]\"（占位，与 ClauseQAQuestionRetriever 三元组格式对齐）。
        """
        _ = skip_exact_question  # 按 context 检索时无「同 question」语义，保留参数以兼容接口
        top_k = max(1, int(top_k))
        qe = self._encode_query(query_question or "")
        scores = np.dot(self._emb_corpus, qe)
        order = np.argsort(-scores)
        out: List[Tuple[str, float, str]] = []
        for idx in order:
            if len(out) >= top_k:
                break
            i = int(idx)
            ctx = self._documents[i]
            out.append((ctx, float(scores[i]), "[context]"))
        return out

    def get_context_for_prompt(
        self,
        query_question: str,
        top_k: int = 3,
        skip_exact_question: bool = False,
        separator: str = "\n\n---\n\n",
    ) -> str:
        chunks = self.retrieve(
            query_question,
            top_k=top_k,
            skip_exact_question=skip_exact_question,
        )
        texts = [c for c, _, _ in chunks if c]
        return separator.join(texts)
