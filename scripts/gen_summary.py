import os
import json
import pandas as pd

def generate_report(results_dir):
    summary = []
    for file in os.listdir(results_dir):
        if file.endswith("_results.json"):
            with open(os.path.join(results_dir, file), "r", encoding="utf-8") as f:
                data = json.load(f)
                res = {"Experiment": data["experiment_name"]}
                res.update(data["metrics"])
                summary.append(res)
    
    if not summary:
        print("未发现结果文件。")
        return

    df = pd.DataFrame(summary).sort_values(by="rougeL", ascending=False)
    print("\n" + "="*30 + " 对比报告 " + "="*30)
    print(df.to_markdown(index=False))
    df.to_csv(os.path.join(results_dir, "final_summary.csv"), index=False)

if __name__ == "__main__":
    generate_report("results/eval")