import torch
import yaml
import os
import json # 新增
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel, LoraConfig # 新增 LoraConfig

def get_pure_test_prompt(model_id, question, system_prompt):
    m_id = model_id.lower()
    if "llama" in m_id or "saul" in m_id:
        return (f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system_prompt}<|eot_id|>"
                f"<|start_header_id|>user<|end_header_id|>\n\n{question}<|eot_id|>"
                f"<|start_header_id|>assistant<|end_header_id|>\n\n")
    elif "qwen" in m_id:
        return (f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
                f"<|im_start|>user\n{question}<|im_end|>\n"
                f"<|im_start|>assistant\n")
    else: # Mistral
        return f"<s>[INST] <<SYS>>\n{system_prompt}\n<</SYS>>\n\n{question} [/INST]"

def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

# 新增：过滤非法参数的函数
def load_refined_peft_config(adapter_path):
    config_json_path = os.path.join(adapter_path, "adapter_config.json")
    with open(config_json_path, "r", encoding="utf-8") as f:
        config_dict = json.load(f)
    
    # 获取当前版本 LoraConfig 支持的所有参数名
    valid_keys = LoraConfig().__dict__.keys()
    
    # 过滤掉不在 valid_keys 里的参数
    # 同时保留 peft_type, task_type 等关键引导参数
    refined_dict = {
        k: v for k, v in config_dict.items() 
        if k in valid_keys or k in ["peft_type", "task_type", "base_model_name_or_path"]
    }
    
    # 特别处理：删除已知会引起报错的冗余参数
    redundant_keys = ['arrow_config', 'corda_config', 'eva_config', 'lora_bias', 'qalora_group_size']
    for k in redundant_keys:
        refined_dict.pop(k, None)
        
    return LoraConfig(**refined_dict)

def run_pure_test():
    EXP_NAME = "sft_instruct"
    TEST_MODELS = [
        "Saul-7B-Instruct-v1", 
        "Meta-Llama3-8B-Instruct", 
        "Qwen2.5-7B-Instruct", 
        "Mistral-7B-Instruct-v0.3"
    ]
    # "answer": "The Contractor must notify the Engineer with a description of the condition(s); justification of the unforeseeability with particular reference to Sub-Clause 2.5 [Site Data and Items of Reference] and any other data that may be contained elsewhere in the Contract Documents; description of adverse effects on the progress and/or increase of the Contractor’s Cost. In the meantime, the Contractor shall continue execution of the Works using proper and reasonable measures (e.g., safety and protection measures) while keeping detailed records of activities on a day-by-day basis ; allow Engineer’s inspection; and follow any Engineer’s instructions.", "contract": "FIDIC_red_book_2527", "section": "4.12.1"}

    # 
    test_question = "What steps must a Contractor take upon encountering unforeseeable physical conditions on Site?"
    system_prompt = "You are a professional legal assistant. Answer precisely based on your knowledge."

    print(f"🧪 启动对比测试 | 目标阶段: {EXP_NAME}")

    for model_name in TEST_MODELS:
        print(f"\n" + "="*60)
        print(f"🤖 正在处理: {model_name}")
        
        cfg_name = model_name
        model_cfg_path = f"configs/models/{cfg_name}.yaml"
        adapter_path = f"models/adapters/{EXP_NAME}/{model_name}"
        
        if not os.path.exists(adapter_path):
            print(f"❌ 找不到适配器目录: {adapter_path}")
            continue
            
        try:
            model_cfg = load_config(model_cfg_path)
            raw_path = model_cfg['model']['pretrained_model_name_or_path']
            base_model_path = os.path.join("models", "pretrained", raw_path.split("/")[-1])
        except:
            base_model_path = os.path.join("models", "pretrained", model_name)

        try:
            tokenizer = AutoTokenizer.from_pretrained(base_model_path)
            tokenizer.pad_token = tokenizer.eos_token
            
            bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
            base_model = AutoModelForCausalLM.from_pretrained(
                base_model_path, quantization_config=bnb_config, device_map="auto", trust_remote_code=True
            )
            
            # --- 修改部分：先过滤配置再加载 ---
            refined_lora_config = load_refined_peft_config(adapter_path)
            model = PeftModel.from_pretrained(
                base_model, 
                adapter_path, 
                config=refined_lora_config # 显式传入过滤后的配置
            )
            # -------------------------------
            
            model.eval()

            prompt = get_pure_test_prompt(model_name, test_question, system_prompt)
            inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

            with torch.no_grad():
                outputs = model.generate(
                    **inputs, 
                    max_new_tokens=200, 
                    do_sample=True, 
                    temperature=0.7, 
                    top_p=0.9,
                    repetition_penalty=1.1,
                    eos_token_id=tokenizer.eos_token_id
                )

            full_res = tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            if "assistant" in full_res.lower():
                answer = full_res.lower().split("assistant")[-1].strip()
            elif "[/INST]" in full_res:
                answer = full_res.split("[/INST]")[-1].strip()
            else:
                answer = full_res[len(tokenizer.decode(inputs[0], skip_special_tokens=True)):].strip()

            print(f"⚖️  回答:\n{answer}")

            del model, base_model
            torch.cuda.empty_cache()

        except Exception as e:
            print(f"❌ 出错: {str(e)}")
            import traceback
            traceback.print_exc() # 打印具体错误堆栈方便调试

if __name__ == "__main__":
    run_pure_test()