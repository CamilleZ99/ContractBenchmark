"""
副本入口：与 eval_pipeline 相同；默认跑「Jina RAG + 仅预训练（无 sft_instruct）」。

用法：
  python scripts/eval_pipeline_rag_context_jina.py
  python scripts/eval_pipeline_rag_context_jina.py --config configs/evals/eval_rag_jina_sft_instruct.yaml
"""
from __future__ import annotations

import os
import runpy
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_CFG = os.path.join(
    _ROOT, "configs", "evals", "eval_rag_jina_pretrained.yaml"
)


def main() -> None:
    if len(sys.argv) <= 1:
        sys.argv = [sys.argv[0], "--config", _DEFAULT_CFG]
    runpy.run_path(
        os.path.join(_ROOT, "scripts", "eval_pipeline.py"),
        run_name="__main__",
    )


if __name__ == "__main__":
    main()
