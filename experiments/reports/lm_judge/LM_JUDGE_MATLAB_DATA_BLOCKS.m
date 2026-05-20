% LM_JUDGE_MATLAB_DATA_BLOCKS.m
% 与 LM_JUDGE_SUMMARY_TABLES.md 一致（229 条样本均值）。
%
% 每块矩阵为 4 行（Llama3, Mistral, Qwen, Saul）× **5 列**，仅含：
%   correctness, completeness, faithfulness, legal_soundness,
%   hallucination_score (5 − mean(hallucination_penalty))。
%
% **不要**把「宽表 7 列」里的第 5 列当成第 5 维：旧版 P 矩阵列顺序曾是
%   …, legal_soundness, hallucination_penalty, hallucination_score, composite
% 若误取「前 5 列」会包含 raw penalty（如 3.6886），这是错的。
% 正确做法是丢掉 hallucination_penalty 与 composite_score，第 5 列用 **5−penalty**（如 1.3114）。

% --- Vanilla：仅官方 Instruct 预训练（无 RAG、无领域 LoRA） ---
data_vanilla_base = [
    1.5482  1.2807  1.1096  2.1754  1.3114;
    1.5983  1.3537  1.2664  2.4148  1.7162;
    1.6157  1.3057  1.1703  2.3362  1.4891;
    1.8559  1.5852  1.3450  2.4541  1.6507
];

% --- Vanilla + sft_basic（无 RAG） ---
data_vanilla_sft = [
    1.8777  1.3406  1.1354  2.1092  1.1223;
    2.1223  1.4236  1.2489  2.2227  1.2489;
    2.4236  2.2533  2.2183  2.9651  2.7860;
    2.0742  1.5371  1.3188  2.2489  1.3537
];

% --- Vanilla + sft_instruct（无 RAG） ---
data_vanilla_sft_instruct = [
    1.9083  1.4716  1.2707  2.2707  1.2838;
    2.2664  1.8908  1.5502  2.5022  1.6638;
    2.3188  2.1878  2.0611  2.9170  2.6114;
    2.2314  1.9214  1.6201  2.5852  1.8908
];

% --- RAG + 金标 context + 仅预训练（无 sft_instruct LoRA） ---
data_rag_gold_base = [
    4.3799  4.1659  4.5939  4.6026  4.7686;
    4.7031  4.7118  4.7249  4.8035  4.8341;
    4.7424  4.6725  4.8297  4.8646  4.9345;
    4.5284  4.4541  4.5852  4.6943  4.7729
];

% --- RAG + 金标 context + sft_instruct ---
data_rag_gold_sft = [
    4.3100  3.7162  3.2445  3.7380  3.1659;
    4.0175  3.4017  2.8428  3.4192  2.7773;
    4.4672  4.1834  4.4847  4.6114  4.8210;
    4.6769  4.4410  4.2358  4.4803  4.2751
];

% --- RAG + Jina 检索 context + 仅预训练（无 sft_instruct LoRA） ---
data_rag_jina_base = [
    3.7729  3.5240  4.1310  4.1703  4.4803;
    4.1572  4.2795  4.3974  4.5153  4.6943;
    4.1754  4.3070  4.5088  4.5702  4.7325;
    4.0480  4.0655  4.2795  4.3755  4.5066
];

% --- RAG + Jina 检索 context + sft_instruct ---
data_rag_jina_sft = [
    3.9782  3.5590  3.4716  3.7817  3.3188;
    3.8035  3.2009  2.8996  3.3974  2.7860;
    4.1441  3.8690  4.2969  4.4105  4.6332;
    4.0262  3.8166  4.0044  4.1878  4.1092
];
