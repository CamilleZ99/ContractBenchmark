import json

in_path = r"data/processed/clauseqa_data_final.jsonl"
out_path = r"data/processed/train_qa_only.jsonl"

target_key = "context"   # 你要清空的列名
mode = "empty"           # "empty" -> ""，"null" -> None，"delete" -> 删除字段

bad_lines = []
with open(in_path, "r", encoding="utf-8") as fin, open(out_path, "w", encoding="utf-8") as fout:
    for i, line in enumerate(fin, 1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception as e:
            bad_lines.append((i, str(e), line[:200]))
            continue

        if target_key in obj:
            if mode == "empty":
                obj[target_key] = ""
            elif mode == "null":
                obj[target_key] = None
            elif mode == "delete":
                obj.pop(target_key, None)

        fout.write(json.dumps(obj, ensure_ascii=False) + "\n")

print("done. bad lines:", len(bad_lines))
if bad_lines:
    print("first bad:", bad_lines[0])
