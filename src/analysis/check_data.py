
from datasets import load_from_disk
import os

def verify_dataset():
    data_path = os.getenv("DATA_PATH", "data/raw/scienceqa")
    
    if not os.path.exists(data_path):
        print(f"❌ 路径不存在: {data_path}")
        return

    print("⏳ 正在加载数据集...")
    data = load_from_disk(data_path)
    train_data = data["validation"]
    
    total_samples = len(train_data)
    print(f"✅ 数据集加载成功！Train Subset 总数据量: {total_samples}")

    # 验证逻辑 1: 检查是否存在 'image' 列
    columns = train_data.column_names
    if "image" not in columns:
        print("🎉 验证通过：数据集中根本没有 'image' 这一列，说明已经彻底清洗！")
        return

    # 验证逻辑 2: 如果有 'image' 列，检查里面是否全是 None
    print("🔍 发现 'image' 列，正在全量扫描是否有真实的图片数据...")
    
    # 过滤出 image 不是 None 的样本
    samples_with_image = train_data.filter(lambda x: x["image"] is not None)
    image_count = len(samples_with_image)
    
    if image_count == 0:
        print("🎉 验证通过：虽然存在 'image' 列，但所有样本的值均为 None，纯文本微调安全！")
    else:
        print(f"⚠️ 警告：数据集中仍然包含 {image_count} 条带图片的样本！")
        print(f"图片样本占比: {(image_count / total_samples) * 100:.2f}%")
        print("\n👇 附：如果你需要清洗它，请在数据预处理脚本中运行以下代码：")
        print('clean_data = train_data.filter(lambda x: x["image"] is None)')

if __name__ == "__main__":
    verify_dataset()