# ContractBenchmark

Benchmark for contract clause question answering with LoRA fine-tuning, Jina dense-retrieval RAG, automatic metrics (ROUGE-L / BLEU / BERTScore-F1), and LLM-as-Judge. Four instruction-tuned backbones: **Llama3-8B**, **Mistral-7B**, **Qwen2.5-7B**, **Saul-7B**.

## Repository layout

```
configs/              # Training and evaluation YAML
data/processed/       # JSONL (question, context, answer)
scripts/              # train_instruct, eval_pipeline, lm_judge_eval, retrieval benchmark
utils/                # Retrievers, metric aggregation
models/pretrained/    # Base checkpoints (paths in eval configs)
models/adapters/      # LoRA adapters (sft_basic, sft_instruct)
experiments/reports/  # Run outputs and summary tables
```

## Experiments

| Setting | Config | Output |
|---------|--------|--------|
| Vanilla base | `configs/evals/eval_vanilla_base_eval_dataset.yaml` | `experiments/reports/vanilla_base/` |
| Vanilla + SFT basic | `configs/evals/eval_vanilla_sft_basic_eval_dataset.yaml` | `experiments/reports/vanilla_sft/` |
| Vanilla + SFT instruct | `configs/evals/eval_sft_instruct_eval_dataset.yaml` | `experiments/reports/vanilla_sft_instruct/` |
| RAG + base | `configs/evals/eval_rag_jina_pretrained.yaml` | `experiments/reports/rag_base_context_jina/` |
| RAG + SFT instruct | `configs/evals/eval_rag_jina_sft_instruct.yaml` | `experiments/reports/rag_sft_context_jina/` |

- **Test set:** `data/processed/eval_dataset.jsonl`
- **RAG corpus / index:** `data/processed/clauseqa_data_final.jsonl`, retriever `utils/clauseqa_context_retriever_jina.py`, embedding `jinaai/jina-embeddings-v2-base-en`, default `retrieval_top_k: 3`

SFT runs load `base_model_path` and optional `adapter_path` from each eval YAML (`models/adapters/sft_instruct/…` or `sft_basic/…`).

## Setup

Python 3.10+ and an NVIDIA GPU are recommended.

```bash
pip install torch transformers peft bitsandbytes accelerate datasets trl
pip install tqdm pyyaml rouge-score sacrebleu bert-score sentence-transformers
```

For the retrieval embedding benchmark, see `scripts/requirements_embedding_eval.txt`.

## Usage

Run commands from the repository root.

### Train LoRA

```bash
python scripts/train_instruct.py \
  --base_cfg configs/base_config.yaml \
  --model_cfg configs/models/Meta-Llama3-8B-Instruct.yaml \
  --exp_cfg configs/experiments/sft_instruct.yaml \
  --output_dir models/adapters/sft_instruct
```

Use `configs/experiments/sft_basic.yaml` and `models/adapters/sft_basic` for the basic SFT track. Switch `configs/models/*.yaml` for other backbones.

### Generate answers and metrics

```bash
python scripts/eval_pipeline.py --config configs/evals/eval_vanilla_base_eval_dataset.yaml
python scripts/eval_pipeline.py --config configs/evals/eval_sft_instruct_eval_dataset.yaml
python scripts/eval_pipeline.py --config configs/evals/eval_rag_jina_pretrained.yaml
python scripts/eval_pipeline.py --config configs/evals/eval_rag_jina_sft_instruct.yaml
```

`eval_pipeline.py` skips experiments whose `*_results.json` already exists; delete a file to re-run.

### LLM-as-Judge

Configure `configs/evals/lm_judge_config.yaml` (or per-model files under `configs/evals/lm_judge/`). Set `LM_JUDGE_API_KEY` or `DEEPINFRA_TOKEN`.

```bash
python scripts/lm_judge_eval.py --config configs/evals/lm_judge_config.yaml
```

### Aggregate metric tables

```bash
python utils/build_metrics_model_experiment_table.py
```

Writes `experiments/reports/metrics_model_experiment_table.md`. Judge summaries: `experiments/reports/lm_judge/LM_JUDGE_SUMMARY_TABLES.md`.

### Retrieval embedding comparison (optional)

```bash
python scripts/run_retrieval_embedding_experiment.py \
  --config configs/evals/retrieval_embedding_experiment.yaml \
  --model jina-v2-base-en
```

## Outputs

| File | Description |
|------|-------------|
| `*_results.json` | Predictions, references, ROUGE-L / BLEU / BERTScore-F1 |
| `*_lm_judge_summary.json` | LLM-as-Judge dimension means |
| `metrics_model_experiment_table.md` | Model × experiment metric matrix |
