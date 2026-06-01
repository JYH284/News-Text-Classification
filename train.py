# train.py - 修复版本
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import random
import jieba
import re

# 导入自定义模块
from config import *
from models.text_cnn import TextCNN
from models.bilstm_attention import BiLSTM_Attention

# ========== 文本预处理函数（直接写在train.py里，避免导入问题） ==========
def clean_text_simple(text):
    """简单的文本清洗"""
    if not isinstance(text, str):
        text = str(text)
    # 去除特殊符号，只保留字母、数字和空格
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    # 去除多余空格
    text = re.sub(r'\s+', ' ', text).strip()
    return text.lower()

def build_vocab_simple(texts, min_freq=2):
    """构建词汇表"""
    from collections import Counter
    word_freq = Counter()
    for text in texts:
        if isinstance(text, str):
            words = text.lower().split()
            word_freq.update(words)
    
    word2idx = {'<PAD>': 0, '<UNK>': 1}
    for word, freq in word_freq.items():
        if freq >= min_freq:
            word2idx[word] = len(word2idx)
    
    print(f"词汇表大小: {len(word2idx)}")
    return word2idx

def text_to_sequence_simple(text, word2idx, max_len=128):
    """文本转序列"""
    if not isinstance(text, str):
        text = str(text)
    words = text.lower().split()
    seq = [word2idx.get(word, word2idx['<UNK>']) for word in words]
    
    if len(seq) > max_len:
        seq = seq[:max_len]
    else:
        seq = seq + [word2idx['<PAD>']] * (max_len - len(seq))
    
    return seq

# ========== 生成模拟数据 ==========
def generate_sample_data():
    """
    生成示例新闻数据用于测试
    """
    print("="*60)
    print("使用模拟数据运行")
    print("="*60)
    
    categories = ['sports', 'technology', 'politics', 'entertainment', 'business']
    categories = categories[:NUM_CLASSES]
    
    sample_texts_by_category = {
        'sports': [
            "basketball game last night was amazing the team won the championship",
            "football match ended with a thrilling goal in the final minute",
            "tennis star advances to the quarter finals after a tough match",
            "swimming competition broke the world record at the olympics",
            "baseball season opens with a home run in the first inning"
        ],
        'technology': [
            "new smartphone released with advanced artificial intelligence features",
            "quantum computing breakthrough promises faster processing power",
            "electric vehicle battery technology improves range significantly",
            "social media platform introduces new privacy settings for users",
            "artificial intelligence model achieves human level performance"
        ],
        'politics': [
            "president announces new economic policy to boost growth",
            "senate passes landmark legislation on climate change",
            "election results show tight race between major candidates",
            "diplomatic talks between countries reach successful agreement",
            "government launches new initiative to reduce unemployment"
        ],
        'entertainment': [
            "movie breaks box office records on opening weekend",
            "music award show honors best artists of the year",
            "streaming service releases highly anticipated original series",
            "celebrity announced as host for upcoming award ceremony",
            "film festival showcases independent movies from around the world"
        ],
        'business': [
            "stock market reaches all time high as economy recovers",
            "company reports record quarterly earnings exceeding expectations",
            "merger between two tech giants approved by regulators",
            "startup raises million dollars in latest funding round",
            "retail chain expands operations to international markets"
        ]
    }
    
    texts = []
    labels = []
    
    for label_idx, category in enumerate(categories):
        samples = sample_texts_by_category.get(category, ["sample text"])
        for i in range(150):  # 每个类别150个样本
            base_text = random.choice(samples)
            texts.append(base_text)
            labels.append(label_idx)
    
    test_texts = []
    test_labels = []
    for label_idx, category in enumerate(categories):
        samples = sample_texts_by_category.get(category, ["sample text"])
        for i in range(50):
            base_text = random.choice(samples)
            test_texts.append(base_text)
            test_labels.append(label_idx)
    
    # 打乱数据
    combined = list(zip(texts, labels))
    random.shuffle(combined)
    texts, labels = zip(*combined)
    
    test_combined = list(zip(test_texts, test_labels))
    random.shuffle(test_combined)
    test_texts, test_labels = zip(*test_combined)
    
    class DataWrapper:
        def __init__(self, data, target):
            self.data = list(data)
            self.target = list(target)
    
    train_data = DataWrapper(texts, labels)
    test_data = DataWrapper(test_texts, test_labels)
    
    print(f"训练集大小: {len(train_data.data)}")
    print(f"测试集大小: {len(test_data.data)}")
    print(f"类别数量: {len(categories)}")
    print(f"类别: {categories}")
    
    return train_data, test_data, categories

class SimpleDataset(Dataset):
    """简单的数据集类"""
    def __init__(self, texts, labels, word2idx, max_len):
        self.texts = texts
        self.labels = labels
        self.word2idx = word2idx
        self.max_len = max_len
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        sequence = text_to_sequence_simple(text, self.word2idx, self.max_len)
        return torch.tensor(sequence, dtype=torch.long), torch.tensor(label, dtype=torch.long)

def train_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for inputs, labels in dataloader:
        inputs = inputs.to(device)
        labels = labels.to(device)
        
        if isinstance(model, BiLSTM_Attention):
            outputs, _ = model(inputs)
        else:
            outputs = model(inputs)
        
        loss = criterion(outputs, labels)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    
    return total_loss / len(dataloader), 100. * correct / total

def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            if isinstance(model, BiLSTM_Attention):
                outputs, _ = model(inputs)
            else:
                outputs = model(inputs)
            
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    return total_loss / len(dataloader), 100. * correct / total, all_preds, all_labels

def train_model(model_name, train_loader, val_loader, test_loader, vocab_size, categories):
    device = torch.device(DEVICE)
    
    if model_name == 'TextCNN':
        model = TextCNN(vocab_size, EMBEDDING_DIM, NUM_CLASSES,
                       filter_sizes=[3, 4, 5], num_filters=100, dropout=DROPOUT)
    else:
        model = BiLSTM_Attention(vocab_size, EMBEDDING_DIM, HIDDEN_DIM,
                                 NUM_CLASSES, num_layers=2, dropout=DROPOUT)
    
    model = model.to(device)
    print(f"\n{model_name} 参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_val_acc = 0
    
    print(f"\n开始训练 {model_name}...")
    print("="*50)
    
    for epoch in range(EPOCHS):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"Epoch {epoch+1}/{EPOCHS}:")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            os.makedirs('saved_models', exist_ok=True)
            torch.save(model.state_dict(), f'saved_models/{model_name}_best.pth')
            print(f"  ✓ 保存模型 (准确率: {val_acc:.2f}%)")
    
    model.load_state_dict(torch.load(f'saved_models/{model_name}_best.pth'))
    test_loss, test_acc, _, _ = evaluate(model, test_loader, criterion, device)
    print(f"\n{model_name} 测试准确率: {test_acc:.2f}%")
    
    return model, history, test_acc

def main():
    print("="*60)
    print("新闻文本分类系统")
    print("="*60)
    
    # 生成数据
    train_data, test_data, categories = generate_sample_data()
    
    # 构建词汇表
    print("\n构建词汇表...")
    word2idx = build_vocab_simple(train_data.data, min_freq=2)
    vocab_size = len(word2idx)
    
    # 转换数据
    print("处理数据...")
    train_sequences = [text_to_sequence_simple(text, word2idx, MAX_SEQ_LEN) for text in train_data.data]
    train_labels = train_data.target
    
    test_sequences = [text_to_sequence_simple(text, word2idx, MAX_SEQ_LEN) for text in test_data.data]
    test_labels = test_data.target
    
    # 划分验证集
    train_seqs, val_seqs, train_labels, val_labels = train_test_split(
        train_sequences, train_labels, test_size=0.1, random_state=42
    )
    
    # 创建数据加载器
    train_dataset = SimpleDataset(train_seqs, train_labels, word2idx, MAX_SEQ_LEN)
    val_dataset = SimpleDataset(val_seqs, val_labels, word2idx, MAX_SEQ_LEN)
    test_dataset = SimpleDataset(test_sequences, test_labels, word2idx, MAX_SEQ_LEN)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    print(f"训练集: {len(train_dataset)} 样本")
    print(f"验证集: {len(val_dataset)} 样本")
    print(f"测试集: {len(test_dataset)} 样本")
    
    # 训练模型
    results = {}
    
    model_cnn, history_cnn, acc_cnn = train_model(
        'TextCNN', train_loader, val_loader, test_loader, vocab_size, categories
    )
    results['TextCNN'] = {'acc': acc_cnn, 'history': history_cnn}
    
    model_bilstm, history_bilstm, acc_bilstm = train_model(
        'BiLSTM_Attention', train_loader, val_loader, test_loader, vocab_size, categories
    )
    results['BiLSTM_Attention'] = {'acc': acc_bilstm, 'history': history_bilstm}
    
    # 结果
    print("\n" + "="*60)
    print("最终结果")
    print("="*60)
    for name, result in results.items():
        print(f"{name}: {result['acc']:.2f}%")
    
    # 保存
    import pickle
    os.makedirs('saved_models', exist_ok=True)
    with open('saved_models/vocab.pkl', 'wb') as f:
        pickle.dump(word2idx, f)
    with open('saved_models/results.pkl', 'wb') as f:
        pickle.dump(results, f)
    with open('saved_models/categories.pkl', 'wb') as f:
        pickle.dump(categories, f)
    
    print("\n训练完成！模型已保存到 saved_models/")

if __name__ == '__main__':
    main()