import json
import random

# 配置路径
INPUT_FILE = "ContractBenchmark/data/clauseqa_data_final.jsonl"  # 这里换成你那个总的、最大的数据文件路径
TRAIN_FILE = "ContractBenchmark/train_split_final.jsonl"
TEST_FILE = "ContractBenchmark/test_split_final.jsonl"

def split_dataset():
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f if line.strip()]
    
    # 随机打乱，保证分布均匀
    random.seed(42) 
    random.shuffle(lines)
    
    # 80% 训练，20% 测试
    split_idx = int(len(lines) * 0.8)
    train_data = lines[:split_idx]
    test_data = lines[split_idx:]
    
    print(f"Total lines: {len(lines)}")
    print(f"Training set: {len(train_data)} (Saved to {TRAIN_FILE})")
    print(f"Test set:     {len(test_data)} (Saved to {TEST_FILE})")
    
    with open(TRAIN_FILE, 'w', encoding='utf-8') as f:
        f.write('\n'.join(train_data))
        
    with open(TEST_FILE, 'w', encoding='utf-8') as f:
        f.write('\n'.join(test_data))

if __name__ == "__main__":
    split_dataset()