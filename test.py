# test.py
import sys
# 设置输出编码为UTF-8，避免乱码
sys.stdout = open(sys.stdout.fileno(), mode='w', encoding='utf-8', buffering=1)

from collections import Counter

print("开始检查数据文件...")
label_counter = Counter()

with open('data/cnews/cnews.train.txt', 'r', encoding='utf-8') as f:
    for i, line in enumerate(f):
        if i >= 10:  # 只看前10行
            break
        line = line.strip()
        if not line:
            print(f"行{i+1}: 空行")
            continue
        parts = line.split('\t')
        if len(parts) != 2:
            print(f"行{i+1}: 格式错误，分割后长度为{len(parts)}，原始行repr: {repr(line)}")
            continue
        label, text = parts
        label_counter[label] += 1
        print(f"行{i+1}: 标签={repr(label)}, 文本前20字符={repr(text[:20])}")

print("\n前10行标签统计:", dict(label_counter))
print("数据文件路径:", 'data/cnews/cnews.train.txt')