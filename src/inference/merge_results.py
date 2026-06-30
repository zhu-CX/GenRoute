
import json
import argparse
import os

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--part0', required=True)
    parser.add_argument('--part1', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()

    # 读取两个分片
    with open(args.part0, 'r', encoding='utf-8') as f:
        data0 = json.load(f)
    with open(args.part1, 'r', encoding='utf-8') as f:
        data1 = json.load(f)

    # 合并数据
    merged_samples = data0.get('samples', []) + data1.get('samples', [])
    merged_data = {
        'len': len(merged_samples),
        'samples': merged_samples
    }

    # 写入最终结果
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(merged_data, f, indent=4, ensure_ascii=False)

    print(f"🔗 Successfully merged {len(data0['samples'])} and {len(data1['samples'])} samples.")
    print(f"📄 Saved combined JSON (Total: {merged_data['len']}) to: {args.output}")

    # (可选) 合并成功后删除中间分片文件，保持文件夹整洁
    os.remove(args.part0)
    os.remove(args.part1)

if __name__ == "__main__":
    main()