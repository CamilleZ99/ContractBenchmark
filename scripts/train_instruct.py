import os
import yaml
import torch
import argparse
from typing import Dict
from datasets import load_dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig, DataCollatorForCompletionOnlyLM

def merge_configs(*configs: Dict) -> Dict:
    result = {}
    for config in configs:
        if not config: continue
        for k, v in config.items():
            if k in result and isinstance(result[k], dict) and isinstance(v, dict):
                result[k] = merge_configs(result[k], v)
            else:
                result[k] = v
    return result

def get_chat_template(model_id: str, example: Dict, system_prompt: str) -> str:
    m_id = model_id.lower()
    c, q, a = example.get("context", ""), example.get("question", ""), example.get("answer", "")
    if "llama-3" in m_id:
        return (f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system_prompt}<|eot_id|>"
                f"<|start_header_id|>user<|end_header_id|>\n\nContext: {c}\nQuestion: {q}<|eot_id|>"
                f"<|start_header_id|>assistant<|end_header_id|>\n\n{a}<|eot_id|>")
    elif "qwen" in m_id:
        return (f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
                f"<|im_start|>user\nContext: {c}\nQuestion: {q}<|im_end|>\n"
                f"<|im_start|>assistant\n{a}<|im_end|>")
    else: 
        return f"<s>[INST] <<SYS>>\n{system_prompt}\n<</SYS>>\n\nContext: {c}\nQuestion: {q} [/INST] {a} </s>"

def train():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_cfg", default="configs/base_config.yaml")
    parser.add_argument("--model_cfg", required=True)
    parser.add_argument("--exp_cfg", required=True)
    parser.add_argument("--output_dir", help="Override output directory")
    args = parser.parse_args()

    # 1. 配置加载
    configs = []
    for cfg_path in [args.base_cfg, args.model_cfg, args.exp_cfg]:
        with open(cfg_path, "r", encoding="utf-8") as f:
            configs.append(yaml.safe_load(f))
    CFG = merge_configs(*configs)

    # 2. 【核心优化】基座模型路径管理
    raw_model_name = CFG['model']['pretrained_model_name_or_path']
    local_base_dir = os.path.join("models", "pretrained", raw_model_name.split("/")[-1])
    
    # 如果本地文件夹不存在或为空，则下载并保存
    if not os.path.exists(local_base_dir) or not os.listdir(local_base_dir):
        print(f"📥 正在下载并缓存基座模型到本地: {local_base_dir}")
        tokenizer = AutoTokenizer.from_pretrained(raw_model_name, trust_remote_code=True)
        tokenizer.save_pretrained(local_base_dir)
        # 预下载基础模型文件
        model_temp = AutoModelForCausalLM.from_pretrained(raw_model_name, torch_dtype="auto", device_map="cpu")
        model_temp.save_pretrained(local_base_dir)
        del model_temp # 释放内存
    
    # 以后推理或微调均使用本地路径
    final_model_path = local_base_dir
    if args.output_dir:
        # 自动在输出路径追加模型名，防止冲突
        CFG["train"]["output_dir"] = os.path.join(args.output_dir, raw_model_name.split("/")[-1])

    print(f"🛠️  使用基座模型: {final_model_path}")
    print(f"📂 权重保存路径: {CFG['train']['output_dir']}")

    # 3. 后续流程 (保持一致)
    # 加载所有数据
    dataset = load_dataset("json", data_files=CFG["data"]["path"])["train"]

    # 1. 立即打乱，防止 Context 重复堆叠导致的快速过拟合
    dataset = dataset.shuffle(seed=CFG["seed"])

    # 2. 自动切分为训练集和验证集
    ds_split = dataset.train_test_split(test_size=1 - CFG["data"]["split_ratio"], seed=CFG["seed"])

    tokenizer = AutoTokenizer.from_pretrained(final_model_path)
    tokenizer.padding_side = "right"
    tokenizer.pad_token = tokenizer.eos_token

    bnb_cfg = BitsAndBytesConfig(**CFG["model"]["quantization"]) if "quantization" in CFG["model"] else None
    model = AutoModelForCausalLM.from_pretrained(
        final_model_path,
        quantization_config=bnb_cfg,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        # 修改这里：将 "flash_attention_2" 改为 "sdpa"
        attn_implementation="sdpa" if torch.cuda.is_available() else "eager"
    )
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(**CFG["lora"]))

    def formatting_func(example):
        return [get_chat_template(final_model_path, 
                                 {"context": c, "question": q, "answer": a}, 
                                 CFG["prompt"]["system"]) 
                for c, q, a in zip(example["context"], example["question"], example["answer"])]

    # collator = DataCollatorForCompletionOnlyLM(response_template="assistant", tokenizer=tokenizer)

    collator = None

    sft_args = SFTConfig(max_seq_length=CFG["data"]["max_seq_length"], packing=False, **CFG["train"])
    trainer = SFTTrainer(
        model=model, args=sft_args, train_dataset=ds_split["train"],
        eval_dataset=ds_split["test"], formatting_func=formatting_func, data_collator=None,
    )

    trainer.train()
    trainer.model.save_pretrained(CFG["train"]["output_dir"])
    tokenizer.save_pretrained(CFG["train"]["output_dir"])

    # 保存测试集到输出目录，方便后续评估
    test_set_path = os.path.join(CFG["train"]["output_dir"], "eval_dataset.jsonl")
    ds_split["test"].to_json(test_set_path, force_ascii=False)
    print(f"✅ 测试集已保存至: {test_set_path}")

if __name__ == "__main__":
    train()