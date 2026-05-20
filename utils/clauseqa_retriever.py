"""
从 clauseqa JSONL 中按「问题」与查询的相似度检索对应条目的 context，供 RAG 评测拼接 prompt。
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _tokenize_simple(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9]+", (text or "").lower())


class ClauseQAQuestionRetriever:
    """
    在构建时加载语料库；对每条查询问题返回最相似的若干条的 context。
    """

    def __init__(
        self,
        jsonl_path: str,
        backend: str = "auto",
        sentence_transformer_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.jsonl_path = os.path.abspath(jsonl_path)
        self.backend = backend
        self.sentence_transformer_model = sentence_transformer_model

        self._rows: List[Dict[str, Any]] = []
        self._questions: List[str] = []

        with open(self.jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                q = (row.get("question") or "").strip()
                if not q:
                    continue
                self._rows.append(row)
                self._questions.append(q)

        if not self._questions:
            raise ValueError(f"未从语料库读取到有效 question: {self.jsonl_path}")

        self._resolved_backend = self._pick_backend(backend)
        self._corpus_matrix: Optional[Any] = None
        self._vectorizer: Optional[Any] = None
        self._st_model: Optional[Any] = None
        self._emb_corpus: Optional[np.ndarray] = None
        self._jaccard_sets: Optional[List[set]] = None

        if self._resolved_backend == "tfidf":
            self._init_tfidf()
        elif self._resolved_backend == "sentence_transformer":
            self._init_sentence_transformer()
        else:
            self._init_jaccard()

        print(
            f"📚 ClauseQA 检索索引: {len(self._questions)} 条, "
            f"backend={self._resolved_backend}, 文件={self.jsonl_path}"
        )

    def _pick_backend(self, backend: str) -> str:
        b = (backend or "auto").lower()
        if b == "auto":
            try:
                from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: F401
                return "tfidf"
            except ImportError:
                pass
            try:
                import sentence_transformers  # noqa: F401
                return "sentence_transformer"
            except ImportError:
                return "jaccard"
        if b == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: F401
            return "tfidf"
        if b in ("sentence_transformer", "st", "sbert"):
            import sentence_transformers  # noqa: F401
            return "sentence_transformer"
        if b == "jaccard":
            return "jaccard"
        raise ValueError(f"未知 retrieval_backend: {backend}")

    def _init_tfidf(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        self._vectorizer = TfidfVectorizer(
            max_features=60_000,
            ngram_range=(1, 2),
            stop_words="english",
            dtype=np.float32,
        )
        self._corpus_matrix = self._vectorizer.fit_transform(self._questions)
        self._similarity_fn = cosine_similarity

    def _init_sentence_transformer(self):
        from sentence_transformers import SentenceTransformer

        self._st_model = SentenceTransformer(self.sentence_transformer_model)
        self._emb_corpus = self._st_model.encode(
            self._questions,
            convert_to_numpy=True,
            show_progress_bar=True,
            normalize_embeddings=True,
        )

    def _init_jaccard(self):
        self._jaccard_sets = [set(_tokenize_simple(q)) for q in self._questions]

    def _scores_tfidf(self, query: str) -> np.ndarray:
        qv = self._vectorizer.transform([query])
        sim = self._similarity_fn(qv, self._corpus_matrix)[0]
        return np.asarray(sim, dtype=np.float64)

    def _scores_st(self, query: str) -> np.ndarray:
        qe = self._st_model.encode(
            [query],
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True,
        )[0]
        return np.dot(self._emb_corpus, qe)

    def _scores_jaccard(self, query: str) -> np.ndarray:
        qset = set(_tokenize_simple(query))
        if not qset:
            return np.zeros(len(self._jaccard_sets), dtype=np.float64)
        scores = np.zeros(len(self._jaccard_sets), dtype=np.float64)
        for i, dset in enumerate(self._jaccard_sets):
            if not dset:
                continue
            inter = len(qset & dset)
            union = len(qset | dset)
            scores[i] = inter / union if union else 0.0
        return scores

    def retrieve(
        self,
        query_question: str,
        top_k: int = 1,
        skip_exact_question: bool = False,
    ) -> List[Tuple[str, float, str]]:
        """
        返回 [(context, score, matched_question), ...] 按相似度降序，长度不超过 top_k。
        """
        top_k = max(1, int(top_k))
        if self._resolved_backend == "tfidf":
            scores = self._scores_tfidf(query_question)
        elif self._resolved_backend == "sentence_transformer":
            scores = self._scores_st(query_question)
        else:
            scores = self._scores_jaccard(query_question)

        order = np.argsort(-scores)
        out: List[Tuple[str, float, str]] = []
        qnorm = (query_question or "").strip()

        for idx in order:
            idx = int(idx)
            row = self._rows[idx]
            mq = self._questions[idx]
            if skip_exact_question and mq == qnorm:
                continue
            ctx = (row.get("context") or "").strip()
            out.append((ctx, float(scores[idx]), mq))
            if len(out) >= top_k:
                break

        # skip_exact_question 且全部被跳过时，退回最相似一条
        if not out and skip_exact_question and len(order):
            idx = int(order[0])
            row = self._rows[idx]
            out.append(
                (
                    (row.get("context") or "").strip(),
                    float(scores[idx]),
                    self._questions[idx],
                )
            )

        return out

    def get_context_for_prompt(
        self,
        query_question: str,
        top_k: int = 1,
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
