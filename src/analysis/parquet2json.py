"""数据集格式转换"""

import pandas as pd

# 1. 定义文件路径
parquet_file_path = os.getenv("PARQUET_PATH", "data/raw/mmlu/mmlu/all/dev-00000-of-00001.parquet")
json_file_path = os.getenv("JSON_PATH", "data/raw/mmlu/json/dev.json")

# 2. 读取 Parquet 文件
df = pd.read_parquet(parquet_file_path)

# 3. 转换为标准 JSON 格式并保存
# orient="records"：将 DataFrame 转换为字典列表格式，对应 JSON 的对象数组
# force_ascii=False：防止非 ASCII 字符（如中文或特殊符号）被转义为 \uXXXX
# indent=4：添加 4 个空格的缩进，使输出结构化，便于人工阅读（如果不需要可删除此参数）
df.to_json(json_file_path, orient="records", force_ascii=False, indent=4)

print(f"标准 JSON 转换完成，文件已保存至: {json_file_path}")