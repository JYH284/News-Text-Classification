# train.py - 健壮版（适配中文标签）
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import pickle
from config import *
from models.text_cnn import TextCNN
from models.bilstm_attention import BiLSTM_Attention
from utils.preprocess import build_vocab, text_to_sequence, NewsDataset

# -------------------- 1. 健壮的数据加载函数 --------------------
def load_data(data_path):
    """读取 cnews 格式文件，返回文本列表和原始中文标签列表"""
    texts, labels = [], []
    with open(data_path, 'r', encoding='utf-8-sig') as f:  # utf-8-sig 自动去除 BOM
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            # 按制表符分割
            parts = line.split('\t')
            if len(parts) < 2:
                # 格式异常，跳过并打印警告（可选）
                # print(f"警告：第 {line_num} 行格式异常，已跳过")
                continue
            label = parts[0].strip()
            text = '\t'.join(parts[1:]).strip()
            if label and text:
                texts.append(text)
                labels.append(label)
    return texts, labels

# -------------------- 2. 加载真实数据 --------------------
print("加载数据...")
train_texts, train_labels_raw = load_data(TRAIN_PATH)
val_texts, val_labels_raw = load_data(VAL_PATH)
test_texts, test_labels_raw = load_data(TEST_PATH)

# 动态构建标签映射
unique_labels = sorted(set(train_labels_raw))
label2idx = {l: i for i, l in enumerate(unique_labels)}
idx2label = {i: l for l, i in label2idx.items()}
NUM_CLASSES = len(unique_labels)
categories = unique_labels   # 中文类别列表

print(f"训练集大小: {len(train_texts)}, 验证集: {len(val_texts)}, 测试集: {len(test_texts)}")
print(f"类别数量: {NUM_CLASSES}")
print(f"类别: {categories}")

# 转换标签为数字索引
train_labels = [label2idx[l] for l in train_labels_raw]
val_labels = [label2idx[l] for l in val_labels_raw]
test_labels = [label2idx[l] for l in test_labels_raw]

# -------------------- 3. 构建词汇表 --------------------
print("构建词汇表...")
word2idx, idx2word = build_vocab(train_texts, min_freq=MIN_WORD_FREQ)
vocab_size = len(word2idx)

# 保存词汇表和类别映射
os.makedirs('saved_models', exist_ok=True)
with open('saved_models/vocab.pkl', 'wb') as f:
    pickle.dump(word2idx, f)
with open('saved_models/categories.pkl', 'wb') as f:
    pickle.dump(categories, f)

# -------------------- 4. 创建 Dataset 和 DataLoader --------------------
train_dataset = NewsDataset(train_texts, train_labels, word2idx, MAX_SEQ_LEN)
val_dataset = NewsDataset(val_texts, val_labels, word2idx, MAX_SEQ_LEN)
test_dataset = NewsDataset(test_texts, test_labels, word2idx, MAX_SEQ_LEN)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# -------------------- 5. 训练函数（含早停） --------------------
def train_model(model_name, train_loader, val_loader, test_loader, vocab_size, num_classes):
    device = torch.device(DEVICE)
    
    if model_name == 'TextCNN':
        model = TextCNN(vocab_size, EMBEDDING_DIM, num_classes,
                        filter_sizes=FILTER_SIZES, num_filters=NUM_FILTERS, dropout=DROPOUT)
    else:
        model = BiLSTM_Attention(vocab_size, EMBEDDING_DIM, HIDDEN_DIM,
                                 num_classes, num_layers=2, dropout=DROPOUT)
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    best_val_acc = 0
    patience_counter = 0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    
    print(f"\n开始训练 {model_name}...")
    for epoch in range(EPOCHS):
        # 训练阶段
        model.train()
        train_loss = 0
        train_correct = 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            if isinstance(model, BiLSTM_Attention):
                outputs, _ = model(inputs)
            else:
                outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            train_correct += (outputs.argmax(1) == labels).sum().item()
        train_acc = 100.0 * train_correct / len(train_loader.dataset)
        train_loss /= len(train_loader)
        
        # 验证阶段
        model.eval()
        val_loss = 0
        val_correct = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                if isinstance(model, BiLSTM_Attention):
                    outputs, _ = model(inputs)
                else:
                    outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                val_correct += (outputs.argmax(1) == labels).sum().item()
        val_acc = 100.0 * val_correct / len(val_loader.dataset)
        val_loss /= len(val_loader)
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}%")
        
        # 保存最佳模型 + 早停
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), f'saved_models/{model_name}_best.pth')
            print(f"  [OK] 保存最佳模型 (Val Acc: {val_acc:.2f}%)")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"  [X] 早停触发，停止训练 {model_name}")
                break
    
    # 测试最佳模型
    model.load_state_dict(torch.load(f'saved_models/{model_name}_best.pth'))
    model.eval()
    test_correct = 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            if isinstance(model, BiLSTM_Attention):
                outputs, _ = model(inputs)
            else:
                outputs = model(inputs)
            test_correct += (outputs.argmax(1) == labels).sum().item()
    test_acc = 100.0 * test_correct / len(test_loader.dataset)
    print(f"{model_name} 测试准确率: {test_acc:.2f}%")
    
    return history, test_acc

# -------------------- 6. 运行训练 --------------------
print("="*60)
print("开始训练 TextCNN 和 BiLSTM_Attention")
print("="*60)

results = {}
history_cnn, acc_cnn = train_model('TextCNN', train_loader, val_loader, test_loader, vocab_size, NUM_CLASSES)
results['TextCNN'] = {'acc': acc_cnn, 'history': history_cnn}

history_bilstm, acc_bilstm = train_model('BiLSTM_Attention', train_loader, val_loader, test_loader, vocab_size, NUM_CLASSES)
results['BiLSTM_Attention'] = {'acc': acc_bilstm, 'history': history_bilstm}

# 保存结果
with open('saved_models/results.pkl', 'wb') as f:
    pickle.dump(results, f)

print("\n最终结果：")
for name, res in results.items():
    print(f"{name}: {res['acc']:.2f}%")