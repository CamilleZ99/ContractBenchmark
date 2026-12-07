# ContractBenchmark

A benchmark for contract-clause question answering using instruction-tuned language models, LoRA fine-tuning, retrieval-augmented generation (RAG), and automatic and LLM-based evaluation.

## Repository contents

| Directory | Contents |
| --- | --- |
| `data/` | Benchmark dataset, train/evaluation splits, and expert-validation materials |
| `supplementary_materials/` | Detailed experimental results and prompt templates |
| `configs/` | Model, training, retrieval, and evaluation configurations |
| `scripts/` | Training, evaluation, retrieval, and expert-sampling scripts |
| `utils/` | Retrieval and data-processing utilities |

## Data

- Full benchmark corpus: `data/processed/clauseqa_data_final.jsonl` (2,290 records).
- Evaluation set: `data/processed/eval_dataset.jsonl` (229 records).
- Training data and alternative splits: `data/processed/`.
- Expert-validation sample and annotation materials: `data/data_for_validation/`.

Gold-context and Jina-retrieved-context runs are distinct experimental settings. Full third-party contract documents are not distributed in this working package. The redistribution terms for extracted contract text remain subject to the original source rights.

## Supplementary material

The [supplementary materials](supplementary_materials/) provide the detailed experimental outputs and the prompt templates used in this study.

- [Experimental reports](supplementary_materials/experiments/reports/): model predictions, automatic evaluation metrics, LLM-as-Judge scores, and retrieval results.
- [Prompt templates](supplementary_materials/prompt_templates/): training, inference, and LLM-as-Judge prompts.

## Reproduce the experiments

Python 3.10+ and an NVIDIA GPU are recommended. Install dependencies:

```bash
pip install torch transformers peft bitsandbytes accelerate datasets trl
pip install tqdm pyyaml rouge-score sacrebleu bert-score sentence-transformers
```

Obtain the base models separately under their respective licenses. Configure their local paths in `configs/models/` and `configs/evals/`. Train adapters as required; model weights are not included.

Run commands from the repository root:

```bash
python scripts/train_instruct.py --base_cfg configs/base_config.yaml --model_cfg configs/models/Meta-Llama3-8B-Instruct.yaml --exp_cfg configs/experiments/sft_instruct.yaml --output_dir models/adapters/sft_instruct
```

| Setting | Evaluation configuration |
| --- | --- |
| Vanilla | `configs/evals/eval_vanilla_base_eval_dataset.yaml` |
| SFT (basic) | `configs/evals/eval_vanilla_sft_basic_eval_dataset.yaml` |
| SFT (instruct) | `configs/evals/eval_sft_instruct_eval_dataset.yaml` |
| RAG | `configs/evals/eval_rag_jina_pretrained.yaml` |
| RAG + SFT (instruct) | `configs/evals/eval_rag_jina_sft_instruct.yaml` |

```bash
python scripts/eval_pipeline.py --config configs/evals/eval_rag_jina_pretrained.yaml
```

For LLM-as-Judge, set `LM_JUDGE_API_KEY` or `DEEPINFRA_TOKEN`, and use the per-run Judge configuration under `configs/evals/lm_judge/`. Never commit credentials.

```bash
python scripts/lm_judge_eval.py --config configs/evals/lm_judge_rag_jina_eval_dataset.yaml
```

For retrieval experiments, install `scripts/requirements_embedding_eval.txt` and run `scripts/run_retrieval_embedding_experiment.py` with `configs/evals/retrieval_embedding_experiment.yaml`.
