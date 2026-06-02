# utils/preprocess.py
import re
import jieba
import pickle
import torch   # 新增导入
from collections import Counter
from torch.utils.data import Dataset, DataLoader

def clean_text(text):
    """文本清洗"""
    # 去除HTML标签
    text = re.sub(r'<.*?>', '', text)
    # 去除特殊符号，只保留中英文和数字
    text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', ' ', text)
    # 去除多余空格
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def tokenize(text):
    """中文分词"""
    return list(jieba.cut(text))

def build_vocab(texts, min_freq=5):
    """
    构建词汇表
    
    Args:
        texts: 文本列表
        min_freq: 最小词频阈值
    
    Returns:
        word2idx: 词到索引的映射
        idx2word: 索引到词的映射
    """
    # 统计词频
    word_freq = Counter()
    total = len(texts)
    print(f"开始构建词汇表，共 {total} 条文本...")
    
    for idx, text in enumerate(texts):
        # 每处理5000条打印一次进度
        if idx % 5000 == 0 and idx > 0:
            print(f"  进度: {idx}/{total} ({100*idx/total:.1f}%)")
        words = tokenize(clean_text(text))
        word_freq.update(words)
    
    print(f"  进度: {total}/{total} (100%)，词频统计完成，开始过滤低频词...")
    
    # 过滤低频词并建立词汇表
    # 特殊token: <PAD>填充, <UNK>未知词
    word2idx = {'<PAD>': 0, '<UNK>': 1}
    for word, freq in word_freq.items():
        if freq >= min_freq:
            word2idx[word] = len(word2idx)
    
    idx2word = {idx: word for word, idx in word2idx.items()}
    
    print(f"词汇表大小: {len(word2idx)}")
    return word2idx, idx2word

def text_to_sequence(text, word2idx, max_len=128):
    """将文本转换为索引序列"""
    words = tokenize(clean_text(text))
    seq = [word2idx.get(word, word2idx['<UNK>']) for word in words]
    
    # 截断或填充
    if len(seq) > max_len:
        seq = seq[:max_len]
    else:
        seq = seq + [word2idx['<PAD>']] * (max_len - len(seq))
    
    return seq

class NewsDataset(Dataset):
    """新闻数据集类"""
    
    def __init__(self, texts, labels, word2idx, max_len=128):
        self.texts = texts
        self.labels = labels
        self.word2idx = word2idx
        self.max_len = max_len
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        sequence = text_to_sequence(text, self.word2idx, self.max_len)
        # 修改：返回 torch 张量，而不是 Python 列表
        return torch.tensor(sequence, dtype=torch.long), torch.tensor(label, dtype=torch.long)