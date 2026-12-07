# Expert Validation Sampling

This validation set was built with a two-stage stratified sampling procedure. First, 20% of the question-level evaluation set was sampled by contract form and question type. Second, model answers for the sampled questions were pooled across four experimental settings and four models, then stratified by setting, model, and LLM-as-Judge score bucket. The final expert annotation set contains 240 blinded model answers.

## Stage 1: Question Sampling

Source file:

```text
data/processed/eval_dataset.jsonl
```

Sampling unit: one question-answer-context item.

Stratification:

```text
contract form x question type
```

Contract form includes `FIDIC` and `NEC`. Question type is a broad contract-topic category derived from the contract form and clause/section topic.

Sampling target: approximately 20% of the evaluation set, with at least one item retained from each non-empty stratum.

| Item | Value |
|---|---:|
| Population size | 229 |
| Sample size | 46 |
| Target fraction | 20.00% |
| Realized fraction | 20.09% |
| Random seed | 20260615 |

### form Distribution

| form | Population n | Sample n | Realized fraction |
|---|---:|---:|---:|
| FIDIC | 168 | 34 | 20.24% |
| NEC | 61 | 12 | 19.67% |

### Question Strata

| Stratum | Population n | Sample n | Realized fraction |
|---|---:|---:|---:|
| FIDIC: Changes, Claims and Compensation Events | 16 | 3 | 18.75% |
| FIDIC: Dispute Avoidance and Resolution | 5 | 1 | 20.00% |
| FIDIC: General, Definitions and Contract Administration | 17 | 3 | 17.65% |
| FIDIC: Parties, Roles, Personnel and Subcontracting | 45 | 9 | 20.00% |
| FIDIC: Payment, Valuation and Final Account | 16 | 3 | 18.75% |
| FIDIC: Quality, Testing, Defects and Materials | 17 | 4 | 23.53% |
| FIDIC: Risk, Liability, Insurance and Exceptional Events | 25 | 5 | 20.00% |
| FIDIC: Suspension, Termination and Post-Termination | 5 | 1 | 20.00% |
| FIDIC: Time, Programme, Progress and Taking Over | 22 | 5 | 22.73% |
| NEC: Changes, Claims and Compensation Events | 15 | 3 | 20.00% |
| NEC: Dispute Avoidance and Resolution | 5 | 1 | 20.00% |
| NEC: General, Definitions and Contract Administration | 6 | 1 | 16.67% |
| NEC: Parties, Roles, Personnel and Subcontracting | 3 | 1 | 33.33% |
| NEC: Payment, Valuation and Final Account | 3 | 1 | 33.33% |
| NEC: Quality, Testing, Defects and Materials | 6 | 1 | 16.67% |
| NEC: Risk, Liability, Insurance and Exceptional Events | 7 | 1 | 14.29% |
| NEC: Suspension, Termination and Post-Termination | 5 | 1 | 20.00% |
| NEC: Time, Programme, Progress and Taking Over | 11 | 2 | 18.18% |

Question-level output:

```text
data/data_for_validation/validation_sample_stratified_20pct.jsonl
```

## Stage 2: Answer Sampling

For each of the 46 sampled questions, answers were collected from four experimental settings and four models:

```text
46 questions x 4 settings x 4 models = 736 candidate answers
```

Experimental settings:

| Setting | Description |
|---|---|
| Base | base model, no SFT, no RAG |
| SFT | SFT instruct, no RAG |
| RAG | base model with retrieved context |
| RAG+SFT | SFT instruct with retrieved context |

Models:

```text
Llama3-8B
Mistral-7B
Qwen2.5-7B
Saul-7B
```

Answer-level stratification:

```text
setting x model x LLM score bucket
```

LLM score buckets are based on `composite_score`:

| Bucket | Range |
|---|---|
| Low | < 2.0 |
| Middle | 2.0-4.0 |
| High | >= 4.0 |

Each `setting x model` pair contributes 15 answers, giving 240 final expert annotation items. If a score bucket has insufficient candidates, the remaining quota is filled from other buckets within the same setting-model pair.

| Item | Value |
|---|---:|
| Candidate answers | 736 |
| Final annotation items | 240 |
| Items per setting | 60 |
| Items per model | 60 |
| Items per setting-model pair | 15 |
| Random seed | 20260616 |

### Setting Distribution

| Setting | Sample n |
|---|---:|
| Base | 60 |
| SFT | 60 |
| RAG | 60 |
| RAG+SFT | 60 |

### Model Distribution

| Model | Sample n |
|---|---:|
| Llama3-8B | 60 |
| Mistral-7B | 60 |
| Qwen2.5-7B | 60 |
| Saul-7B | 60 |

### Score Bucket Distribution

| Bucket | Sample n |
|---|---:|
| Low | 112 |
| Middle | 75 |
| High | 53 |

### Answer Strata

| Setting | Model | Low | Middle | High | Total |
|---|---|---:|---:|---:|---:|
| Base | Llama3-8B | 13 | 2 | 0 | 15 |
| Base | Mistral-7B | 11 | 4 | 0 | 15 |
| Base | Qwen2.5-7B | 10 | 5 | 0 | 15 |
| Base | Saul-7B | 10 | 5 | 0 | 15 |
| SFT | Llama3-8B | 10 | 5 | 0 | 15 |
| SFT | Mistral-7B | 9 | 5 | 1 | 15 |
| SFT | Qwen2.5-7B | 5 | 5 | 5 | 15 |
| SFT | Saul-7B | 9 | 5 | 1 | 15 |
| RAG | Llama3-8B | 5 | 5 | 5 | 15 |
| RAG | Mistral-7B | 1 | 5 | 9 | 15 |
| RAG | Qwen2.5-7B | 5 | 4 | 6 | 15 |
| RAG | Saul-7B | 5 | 5 | 5 | 15 |
| RAG+SFT | Llama3-8B | 5 | 5 | 5 | 15 |
| RAG+SFT | Mistral-7B | 5 | 5 | 5 | 15 |
| RAG+SFT | Qwen2.5-7B | 4 | 5 | 6 | 15 |
| RAG+SFT | Saul-7B | 5 | 5 | 5 | 15 |

## Final Files

Expert annotation should use the blinded file:

```text
data/data_for_validation/expert_annotation_sample_blind.csv
```

The blinded file contains the question, context, reference answer, candidate answer, and empty expert scoring columns. It does not contain model names, experimental settings, LLM scores, or LLM rationales.

The metadata file for agreement analysis is:

```text
data/data_for_validation/expert_annotation_sample_with_metadata.csv
```

## Annotation Recommendation

If possible, a partial-overlap design is recommended so that inter-expert agreement can be estimated. The shared subset can be used to report metrics such as weighted Cohen's kappa, Spearman correlation, exact agreement, within-one agreement, and MAE.

Recommended allocation:

| Subset | Expert A | Expert B |
|---|:---|:---|
| Shared subset | 60 | 60 |
| Expert A only | 90 | 0 |
| Expert B only | 0 | 90 |
| Total per expert | 150 | 150 |

