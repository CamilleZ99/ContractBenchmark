#!/bin/bash

# ==============================================================================
# ContractBenchmark 自动化对比实验脚本 (最终闭环版)
# 确保在 ContractBenchmark 根目录下运行
# ==============================================================================

# 1. 确保基础物理目录存在
mkdir -p models/pretrained
mkdir -p models/adapters/sft_basic
mkdir -p models/adapters/sft_instruct

# 定义变量
SCRIPTS_DIR="scripts"
CONFIGS_DIR="configs"
MODELS_DIR="models"

EXPERIMENTS=("sft_instruct" ) #"sft_basic"
MODELS=(
    #"Saul-7B-Instruct-v1" 
    "Llama3-8B-Instruct" 
    #"Qwen2.5-7B-Instruct" 
    #"Mistral-7B-Instruct-v0.3"
)

# 循环开始
for EXP in "${EXPERIMENTS[@]}"; do
    for MODEL in "${MODELS[@]}"; do
        
        # 【对齐逻辑】train_instruct.py 会在 output_dir 后面自动拼接模型名
        # 所以我们检查这个拼接后的完整路径是否存在成功标志
        CHECK_DIR="$MODELS_DIR/adapters/$EXP/$MODEL"
        
        echo "=========================================================="
        echo "🔍 检查进度: $EXP | $MODEL"
        
        # 断点续传判断：检查是否存在关键权重文件
        if [ -f "$CHECK_DIR/adapter_model.safetensors" ] || [ -f "$CHECK_DIR/adapter_model.bin" ]; then
            echo "✅ 检测到已完成结果，跳过此任务。"
            echo "=========================================================="
            continue
        fi

        echo "🚀 启动训练: $EXP"
        echo "🤖 目标模型: $MODEL"
        echo "=========================================================="

        # 设置输出根路径 (train_instruct.py 会处理子目录拼接)
        # 对应你代码里的 FINAL_OUT="models/adapters/$EXP"
        OUTPUT_BASE="$MODELS_DIR/adapters/$EXP"

        # 执行训练脚本 (严格保留你原始代码中的参数传递方式)
        /home/hdec/anaconda3/envs/rag_final/bin/python "$SCRIPTS_DIR/train_instruct.py" \
            --base_cfg "$CONFIGS_DIR/base_config.yaml" \
            --model_cfg "$CONFIGS_DIR/models/$MODEL.yaml" \
            --exp_cfg "$CONFIGS_DIR/experiments/$EXP.yaml" \
            --output_dir "$OUTPUT_BASE"

        # 检查 Python 退出码
        if [ $? -eq 0 ]; then
            echo "✨ 成功完成: $MODEL ($EXP)"
        else
            echo "❌ 失败报错: $MODEL ($EXP)"
            # 记录失败任务到文件便于后续重跑
            echo "$(date): $MODEL-$EXP Failed" >> experiment_errors.log
        fi
        
        echo -e "----------------------------------------------------------\n"
    done
done

echo "🎉 所有对比实验任务已处理完毕！"