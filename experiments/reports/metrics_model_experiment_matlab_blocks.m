% metrics_model_experiment_matlab_blocks.m
% 与 experiments/reports/metrics_model_experiment_table.md 一致：
%   - 主表：ROUGE-L / BLEU / BERTScore-F1
%   - 第二个表（LLM-as-Judge）：composite_score（单元格中分号前的数值）
%
% 每个矩阵布局相同（与「dataframe」式排布一致）：
%   行：Llama3-8B, Mistral-7B, Qwen2.5-7B, Saul-7B
%   列：Base (vanilla) | SFT instruct (vanilla) | RAG + Base | RAG + SFT instruct
% （不含 SFT basic 列。）

% --- ROUGE-L ---
% Cols: Base(vanilla), SFT instruct(vanilla), RAG+Base, RAG+SFT instruct
rougeL = [
    0.0857  0.0654  0.3229  0.1518;
    0.1012  0.0844  0.2616  0.0907;
    0.0755  0.2936  0.3106  0.4214;
    0.1142  0.1423  0.2412  0.1908
];

% --- BLEU ---
bleu = [
    0.0069  0.0104  0.0993  0.0224;
    0.0081  0.0135  0.0689  0.0211;
    0.0051  0.0844  0.0898  0.1905;
    0.0102  0.0161  0.0528  0.0380
];

% --- BERTScore-F1 ---
bertScore_f1 = [
    0.7276  0.7175  0.8314  0.7606;
    0.7431  0.7179  0.8177  0.7279;
    0.7198  0.8228  0.8307  0.8528;
    0.7506  0.7505  0.7934  0.7731
];

% --- LLM-as-Judge：composite_score（第二个表；与 lm_judge_eval summary 一致） ---
% Cols: Base(vanilla), SFT instruct(vanilla), RAG+Base, RAG+SFT instruct
lmj_composite = [
    1.176  1.329  4.371  3.322;
    1.318  1.624  4.687  2.945;
    1.254  2.017  4.758  4.387;
    1.431  1.683  4.501  4.256
];
