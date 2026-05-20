% LM_JUDGE_P_MATRICES.m
% Values from experiments/reports/lm_judge/*_results_lm_judge_summary.json (means, 229 samples).
%
% P_* : each row is one model checkpoint; **5 columns only** (no hallucination_penalty, no composite_score):
%   1 correctness
%   2 completeness
%   3 faithfulness
%   4 legal_soundness
%   5 hallucination_score = 5 - mean(hallucination_penalty)  (higher better; NOT raw penalty)
%
% Stats_* (2x5): row1 = mean across models per column; row2 = sample std across models (ddof=1).
%
% Missing runs: NaN in that row when no summary JSON exists yet.

% --- vanilla_base ---
% Vanilla：仅 Base 权重生成（无 RAG、无本仓库 SFT）
% Rows: Llama3-8B-Base, Mistral-7B-Base, Qwen2.5-7B-Base, Saul-7B-Base
P_vanilla_base = [
    1.5482  1.2807  1.1096  2.1754  1.3114
    1.5983  1.3537  1.2664  2.4148  1.7162
    1.6157  1.3057  1.1703  2.3362  1.4891
    1.8559  1.5852  1.3450  2.4541  1.6507
];
Stats_vanilla_base = [
    1.6545  1.3813  1.2228  2.3451  1.5419;  % mean across models
    0.1373  0.1393  0.1039  0.1233  0.1809;  % std
];

% --- vanilla_sft ---
% Vanilla + sft_basic（无 RAG）
% Rows: Llama3-8B-SFT, Mistral-7B-SFT, Qwen2.5-7B-SFT, Saul-7B-SFT
P_vanilla_sft = [
    1.8777  1.3406  1.1354  2.1092  1.1223
    2.1223  1.4236  1.2489  2.2227  1.2489
    2.4236  2.2533  2.2183  2.9651  2.7860
    2.0742  1.5371  1.3188  2.2489  1.3537
];
Stats_vanilla_sft = [
    2.1244  1.6386  1.4804  2.3865  1.6277;  % mean
    0.2258  0.4176  0.4977  0.3905  0.7780;  % std
];

% --- vanilla_sft_instruct ---
% Vanilla + sft_instruct（无 RAG）
% Rows: Llama3-8B-SFT, Mistral-7B-SFT, Qwen2.5-7B-SFT, Saul-7B-SFT
P_vanilla_sft_instruct = [
    1.9083  1.4716  1.2707  2.2707  1.2838
    2.2664  1.8908  1.5502  2.5022  1.6638
    2.3188  2.1878  2.0611  2.9170  2.6114
    2.2314  1.9214  1.6201  2.5852  1.8908
];
Stats_vanilla_sft_instruct = [
    2.1812  1.8679  1.6255  2.5688  1.8624;  % mean
    0.1855  0.2960  0.3273  0.2676  0.5586;  % std
];

% --- rag_base_context_jina ---
% RAG + Jina 检索 context + Base（无 sft_instruct LoRA）
% Rows: Llama3-8B-Base, Mistral-7B-Base, Qwen2.5-7B-Base, Saul-7B-Base
P_rag_base_context_jina = [
    3.7729  3.5240  4.1310  4.1703  4.4803
    4.1572  4.2795  4.3974  4.5153  4.6943
    4.1754  4.3070  4.5088  4.5702  4.7325
    4.0480  4.0655  4.2795  4.3755  4.5066
];
Stats_rag_base_context_jina = [
    4.0384  4.0440  4.3292  4.4078  4.6034;  % mean
    0.1857  0.3631  0.1619  0.1783  0.1284;  % std
];

% --- rag_sft_context_jina ---
% RAG + Jina 检索 context + sft_instruct（SFT-RAG 权重）
% Rows: Llama3-8B-SFT-RAG, Mistral-7B-SFT-RAG, Qwen2.5-7B-SFT-RAG, Saul-7B-SFT-RAG
P_rag_sft_context_jina = [
    3.9782  3.5590  3.4716  3.7817  3.3188
    3.8035  3.2009  2.8996  3.3974  2.7860
    4.1441  3.8690  4.2969  4.4105  4.6332
    4.0262  3.8166  4.0044  4.1878  4.1092
];
Stats_rag_sft_context_jina = [
    3.9880  3.6114  3.6681  3.9444  3.7118;  % mean
    0.1414  0.3054  0.6158  0.4480  0.8203;  % std
];
