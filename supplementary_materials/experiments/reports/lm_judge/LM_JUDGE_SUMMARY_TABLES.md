# LLM-as-Judge 均值汇总表

各表为同一类实验；**行**为模型（顺序固定）；**列**为 Judge 维度均值（229 条样本，与 `merged_`* / summary / jsonl 一致）。

维度顺序：`correctness`, `completeness`, `faithfulness`, `legal_soundness`, `hallucination_score (5−penalty)`（由均惩罚分换算：`5 - mean(hallucination_penalty)`，与对每条样本先算 `5 - penalty` 再取均值一致）, `hallucination_penalty`, `composite_score`（见 `scripts/lm_judge_eval.py` 中 `_composite_score_from_parts`）。

**RAG + 金标 context** 两表的数据来自 `supplementary_materials/experiments/reports/backup_not_for_experiment/rag_{base,sft}__*_results_lm_judge_summary.json`（仓库内当前可找到的 summary）；其余来自 `supplementary_materials/experiments/reports/lm_judge/*_results_lm_judge_summary.json`。

## Vanilla：仅官方 Instruct 预训练（无 RAG、无领域 LoRA）


| 模型                       | correctness | completeness | faithfulness | legal_soundness | hallucination_score (5−penalty) | hallucination_penalty | composite_score |
| ------------------------ | ----------- | ------------ | ------------ | --------------- | ------------------------------- | --------------------- | --------------- |
| Llama3-8B-instruct       | 1.5482      | 1.2807       | 1.1096       | 2.1754          | 1.3114                          | 3.6886                | 1.1761          |
| Mistral-7B-Instruct-v0.3 | 1.5983      | 1.3537       | 1.2664       | 2.4148          | 1.7162                          | 3.2838                | 1.3179          |
| Qwen2.5-7B-instruct      | 1.6157      | 1.3057       | 1.1703       | 2.3362          | 1.4891                          | 3.5109                | 1.2544          |
| Saul-7B-Instruct-v1      | 1.8559      | 1.5852       | 1.3450       | 2.4541          | 1.6507                          | 3.3493                | 1.4311          |


## Vanilla + sft_basic（无 RAG）


| 模型                       | correctness | completeness | faithfulness | legal_soundness | hallucination_score (5−penalty) | hallucination_penalty | composite_score |
| ------------------------ | ----------- | ------------ | ------------ | --------------- | ------------------------------- | --------------------- | --------------- |
| Llama3-8B-instruct       | 1.8777      | 1.3406       | 1.1354       | 2.1092          | 1.1223                          | 3.8777                | 1.2241          |
| Mistral-7B-Instruct-v0.3 | 2.1223      | 1.4236       | 1.2489       | 2.2227          | 1.2489                          | 3.7511                | 1.3431          |
| Qwen2.5-7B-instruct      | 2.4236      | 2.2533       | 2.2183       | 2.9651          | 2.7860                          | 2.2140                | 2.1240          |
| Saul-7B-Instruct-v1      | 2.0742      | 1.5371       | 1.3188       | 2.2489          | 1.3537                          | 3.6463                | 1.3857          |


## Vanilla + sft_instruct（无 RAG）


| 模型                       | correctness | completeness | faithfulness | legal_soundness | hallucination_score (5−penalty) | hallucination_penalty | composite_score |
| ------------------------ | ----------- | ------------ | ------------ | --------------- | ------------------------------- | --------------------- | --------------- |
| Llama3-8B-instruct       | 1.9083      | 1.4716       | 1.2707       | 2.2707          | 1.2838                          | 3.7162                | 1.3285          |
| Mistral-7B-Instruct-v0.3 | 2.2664      | 1.8908       | 1.5502       | 2.5022          | 1.6638                          | 3.3362                | 1.6244          |
| Qwen2.5-7B-instruct      | 2.3188      | 2.1878       | 2.0611       | 2.9170          | 2.6114                          | 2.3886                | 2.0172          |
| Saul-7B-Instruct-v1      | 2.2314      | 1.9214       | 1.6201       | 2.5852          | 1.8908                          | 3.1092                | 1.6835          |


## RAG + 金标 context + 仅预训练（无 sft_instruct LoRA）


| 模型                       | correctness | completeness | faithfulness | legal_soundness | hallucination_score (5−penalty) | hallucination_penalty | composite_score |
| ------------------------ | ----------- | ------------ | ------------ | --------------- | ------------------------------- | --------------------- | --------------- |
| Llama3-8B-instruct       | 4.3799      | 4.1659       | 4.5939       | 4.6026          | 4.7686                          | 0.2314                | 4.3714          |
| Mistral-7B-Instruct-v0.3 | 4.7031      | 4.7118       | 4.7249       | 4.8035          | 4.8341                          | 0.1659                | 4.6867          |
| Qwen2.5-7B-instruct      | 4.7424      | 4.6725       | 4.8297       | 4.8646          | 4.9345                          | 0.0655                | 4.7577          |
| Saul-7B-Instruct-v1      | 4.5284      | 4.4541       | 4.5852       | 4.6943          | 4.7729                          | 0.2271                | 4.5007          |


## RAG + 金标 context + sft_instruct


| 模型                       | correctness | completeness | faithfulness | legal_soundness | hallucination_score (5−penalty) | hallucination_penalty | composite_score |
| ------------------------ | ----------- | ------------ | ------------ | --------------- | ------------------------------- | --------------------- | --------------- |
| Llama3-8B-instruct       | 4.3100      | 3.7162       | 3.2445       | 3.7380          | 3.1659                          | 1.8341                | 3.3221          |
| Mistral-7B-Instruct-v0.3 | 4.0175      | 3.4017       | 2.8428       | 3.4192          | 2.7773                          | 2.2227                | 2.9452          |
| Qwen2.5-7B-instruct      | 4.4672      | 4.1834       | 4.4847       | 4.6114          | 4.8210                          | 0.1790                | 4.3870          |
| Saul-7B-Instruct-v1      | 4.6769      | 4.4410       | 4.2358       | 4.4803          | 4.2751                          | 0.7249                | 4.2565          |


## RAG + Jina 检索 context + 仅预训练（无 sft_instruct LoRA）


| 模型                       | correctness | completeness | faithfulness | legal_soundness | hallucination_score (5−penalty) | hallucination_penalty | composite_score |
| ------------------------ | ----------- | ------------ | ------------ | --------------- | ------------------------------- | --------------------- | --------------- |
| Llama3-8B-instruct       | 3.7729      | 3.5240       | 4.1310       | 4.1703          | 4.4803                          | 0.5197                | 3.7729          |
| Mistral-7B-Instruct-v0.3 | 4.1572      | 4.2795       | 4.3974       | 4.5153          | 4.6943                          | 0.3057                | 4.2545          |
| Qwen2.5-7B-instruct      | 4.1754      | 4.3070       | 4.5088       | 4.5702          | 4.7325                          | 0.2675                | 4.3169          |
| Saul-7B-Instruct-v1      | 4.0480      | 4.0655       | 4.2795       | 4.3755          | 4.5066                          | 0.4934                | 4.0629          |


## RAG + Jina 检索 context + sft_instruct


| 模型                       | correctness | completeness | faithfulness | legal_soundness | hallucination_score (5−penalty) | hallucination_penalty | composite_score |
| ------------------------ | ----------- | ------------ | ------------ | --------------- | ------------------------------- | --------------------- | --------------- |
| Llama3-8B-instruct       | 3.9782      | 3.5590       | 3.4716       | 3.7817          | 3.3188                          | 1.6812                | 3.3091          |
| Mistral-7B-Instruct-v0.3 | 3.8035      | 3.2009       | 2.8996       | 3.3974          | 2.7860                          | 2.2140                | 2.8652          |
| Qwen2.5-7B-instruct      | 4.1441      | 3.8690       | 4.2969       | 4.4105          | 4.6332                          | 0.3668                | 4.0843          |
| Saul-7B-Instruct-v1      | 4.0262      | 3.8166       | 4.0044       | 4.1878          | 4.1092                          | 0.8908                | 3.7855          |


---

**说明**：单元格为 `—` 表示未找到对应 `merged_*_eval_dataset.json` 中的条目，且无同名的 `*_lm_judge_summary.json` / `*_lm_judge.jsonl` 可回算（通常该实验尚未跑 LLM Judge）。