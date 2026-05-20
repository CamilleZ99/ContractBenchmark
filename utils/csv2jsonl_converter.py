import pandas as pd
import json
import os
from pathlib import Path

csv_path = r"ContractBenchmark/data/clauseqa_data_final.csv"  # 实为CSV
jsonl_path = r"ContractBenchmark/data/clauseqa_data_final.jsonl"

# 1) 检查 CSV 文件的有效性：确保没有无效的换行符、空列，且数据格式正确
def check_csv_validity(csv_path):
    try:
        # 尝试读取文件的前几行以确认其内容
        with open(csv_path, 'r', encoding='utf-8') as f:
            first_lines = [next(f) for _ in range(5)]
        
        # 检查文件是否含有不一致的换行符或其他特殊字符
        for line in first_lines:
            if '\n' in line or '\r' in line:
                print(f"警告：第一个几行中发现换行符：{line}")
        
        # 使用 Pandas 读取 CSV 文件并检查是否有空列
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False, na_filter=False)

        # 清理换行符，删除字段中的换行符
        for col in ['question', 'context', 'answer']:
            if col in df.columns:
                df[col] = df[col].apply(lambda x: x.replace('\n', ' ').replace('\r', ' ') if isinstance(x, str) else x)

        # 检查空列（完全为空的列）
        empty_columns = df.columns[df.isnull().all()]
        if not empty_columns.empty:
            print(f"警告：以下列是完全空的，可能需要删除或处理：{empty_columns.tolist()}")

        # 检查是否有空行
        empty_rows = df.isnull().all(axis=1)
        if empty_rows.any():
            print(f"警告：发现空行，准备删除。")

        # 删除空行
        df = df[~empty_rows].reset_index(drop=True)
        return df
    
    except Exception as e:
        print(f"检查 CSV 文件时发生错误: {e}")
        return None

# 2) 读取并检查 CSV 文件
df = check_csv_validity(csv_path)
if df is None:
    print("CSV 文件无效，停止处理。")
    exit()

# 3) 统一列名（可按你文件的真实列名调整）
col_map = {
    "contract": "contract",
    "section": "section",
    "question": "question",
    "context": "context",
    "answer": "answer",
}

# 容错：去掉可能的空格/大小写
df.columns = [c.strip() for c in df.columns]
df = df.rename(columns={c: col_map.get(c.lower(), c) for c in df.columns})

# 4) 清洗：全部转为字符串、去掉首尾空白；缺失填空串
for c in ["question", "context", "answer", "contract", "section"]:
    if c not in df.columns:
        df[c] = ""  # 如果列缺失，创建空列
    df[c] = df[c].astype(str).map(lambda x: "" if x.lower() in ("nan", "none") else x).str.strip()

# 5) 可选：只保留关键列，且至少保留有 question & answer 的行
df = df[["question", "context", "answer", "contract", "section"]]  # 新增 contract 和 section 列
df = df[(df["question"] != "") & (df["answer"] != "")].reset_index(drop=True)

# 6) 检查写入权限
if not os.access(os.path.dirname(jsonl_path), os.W_OK):
    print(f"错误：无法写入文件到目录 {os.path.dirname(jsonl_path)}。请检查权限。")
    exit()

# 7) 写 JSONL
try:
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for rec in df.to_dict(orient="records"):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"转换完成！共 {len(df)} 条。输出：{jsonl_path}")
except PermissionError as e:
    print(f"错误：写入文件时发生权限错误。请确保你有对目标文件夹的写入权限。")
except Exception as e:
    print(f"发生错误：{e}")
