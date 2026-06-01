# evaluate.py - 完整修复版本
import os
import torch
import pickle
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
from torch.utils.data import DataLoader, Dataset
import re
import random

from config import *
from models.text_cnn import TextCNN
from models.bilstm_attention import BiLSTM_Attention

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# ========== 复制 train.py 中的预处理函数 ==========
def text_to_sequence_simple(text, word2idx, max_len=128):
    """文本转序列"""
    if not isinstance(text, str):
        text = str(text)
    words = text.lower().split()
    seq = [word2idx.get(word, word2idx.get('<UNK>', 1)) for word in words]
    
    if len(seq) > max_len:
        seq = seq[:max_len]
    else:
        seq = seq + [word2idx.get('<PAD>', 0)] * (max_len - len(seq))
    
    return seq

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

# ========== 生成测试数据 ==========
def generate_test_data():
    """生成测试数据"""
    categories = ['sports', 'technology', 'politics', 'entertainment', 'business']
    categories = categories[:NUM_CLASSES]
    
    sample_texts_by_category = {
        'sports': [
            "basketball game last night was amazing the team won",
            "football match ended with a thrilling goal",
            "tennis star advances to the quarter finals",
            "swimming competition broke the world record",
            "baseball season opens with a home run"
        ],
        'technology': [
            "new smartphone released with advanced features",
            "quantum computing breakthrough promises faster processing",
            "electric vehicle battery technology improves",
            "artificial intelligence model achieves human level"
        ],
        'politics': [
            "president announces new economic policy",
            "senate passes landmark legislation",
            "election results show tight race",
            "diplomatic talks reach successful agreement"
        ],
        'entertainment': [
            "movie breaks box office records",
            "music award show honors best artists",
            "streaming service releases new series",
            "film festival showcases independent movies"
        ],
        'business': [
            "stock market reaches all time high",
            "company reports record quarterly earnings",
            "merger between tech giants approved",
            "startup raises million dollars"
        ]
    }
    
    test_texts = []
    test_labels = []
    for label_idx, category in enumerate(categories):
        samples = sample_texts_by_category.get(category, ["sample text"])
        for i in range(30):
            base_text = random.choice(samples)
            test_texts.append(base_text)
            test_labels.append(label_idx)
    
    # 打乱
    combined = list(zip(test_texts, test_labels))
    random.shuffle(combined)
    test_texts, test_labels = zip(*combined)
    
    class DataWrapper:
        def __init__(self, data, target):
            self.data = list(data)
            self.target = list(target)
    
    return DataWrapper(test_texts, test_labels), categories

def load_data_and_models():
    """加载数据和模型"""
    device = torch.device(DEVICE)
    
    # 加载词汇表
    with open('saved_models/vocab.pkl', 'rb') as f:
        word2idx = pickle.load(f)
    
    # 加载结果
    with open('saved_models/results.pkl', 'rb') as f:
        results = pickle.load(f)
    
    # 加载类别
    with open('saved_models/categories.pkl', 'rb') as f:
        categories = pickle.load(f)
    
    vocab_size = len(word2idx)
    
    # 生成测试数据
    test_data, _ = generate_test_data()
    
    # 处理测试数据
    test_sequences = [text_to_sequence_simple(text, word2idx, MAX_SEQ_LEN) for text in test_data.data]
    test_labels = test_data.target
    test_dataset = SimpleDataset(test_sequences, test_labels, word2idx, MAX_SEQ_LEN)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # 加载模型
    models = {}
    for model_name in results.keys():
        if model_name == 'TextCNN':
            model = TextCNN(vocab_size, EMBEDDING_DIM, NUM_CLASSES,
                           filter_sizes=[3,4,5], num_filters=100, dropout=DROPOUT)
        else:
            model = BiLSTM_Attention(vocab_size, EMBEDDING_DIM, HIDDEN_DIM,
                                     NUM_CLASSES, num_layers=2, dropout=DROPOUT)
        
        model.load_state_dict(torch.load(f'saved_models/{model_name}_best.pth', 
                                         map_location=torch.device('cpu')))
        model = model.to(device)
        model.eval()
        models[model_name] = model
    
    return models, results, test_loader, categories, device

def plot_training_curves(results):
    """绘制训练曲线"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = {'TextCNN': 'blue', 'BiLSTM_Attention': 'orange'}
    
    for model_name, result in results.items():
        history = result['history']
        epochs = range(1, len(history['train_loss']) + 1)
        
        axes[0].plot(epochs, history['train_loss'], label=f'{model_name} (Train)', 
                    color=colors[model_name], marker='o', markersize=3)
        axes[0].plot(epochs, history['val_loss'], label=f'{model_name} (Val)', 
                    color=colors[model_name], linestyle='--', marker='s', markersize=3)
        
        axes[1].plot(epochs, history['train_acc'], label=f'{model_name} (Train)', 
                    color=colors[model_name], marker='o', markersize=3)
        axes[1].plot(epochs, history['val_acc'], label=f'{model_name} (Val)', 
                    color=colors[model_name], linestyle='--', marker='s', markersize=3)
    
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('训练与验证损失曲线')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('训练与验证准确率曲线')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✓ 训练曲线已保存为 training_curves.png")

def plot_confusion_matrix(model, model_name, test_loader, device, categories):
    """绘制混淆矩阵"""
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            if isinstance(model, BiLSTM_Attention):
                outputs, _ = model(inputs)
            else:
                outputs = model(inputs)
            
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    cm = confusion_matrix(all_labels, all_preds)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=categories, yticklabels=categories)
    plt.xlabel('预测类别')
    plt.ylabel('真实类别')
    plt.title(f'{model_name} 混淆矩阵')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(f'{model_name}_confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"✓ {model_name} 混淆矩阵已保存")
    
    # 打印分类报告
    print(f"\n{model_name} 分类报告:")
    print(classification_report(all_labels, all_preds, target_names=categories))

def plot_model_comparison(results):
    """绘制模型对比柱状图"""
    models = list(results.keys())
    accuracies = [results[m]['acc'] for m in models]
    
    plt.figure(figsize=(8, 6))
    bars = plt.bar(models, accuracies, color=['#3498db', '#e74c3c'])
    plt.xlabel('模型')
    plt.ylabel('测试准确率 (%)')
    plt.title('模型性能对比')
    plt.ylim(0, 100)
    
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{acc:.1f}%', ha='center', va='bottom', fontsize=12)
    
    plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✓ 模型对比图已保存为 model_comparison.png")

def plot_predictions_analysis(results):
    """绘制预测分析图"""
    models = list(results.keys())
    accuracies = [results[m]['acc'] for m in models]
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # 准确率柱状图
    axes[0].bar(models, accuracies, color=['#3498db', '#e74c3c'])
    axes[0].set_ylabel('准确率 (%)')
    axes[0].set_title('模型测试准确率对比')
    axes[0].set_ylim(0, 100)
    for i, (bar, acc) in enumerate(zip(axes[0].patches, accuracies)):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f'{acc:.1f}%', ha='center', va='bottom')
    
    # 准确率差异
    diff = accuracies[1] - accuracies[0] if len(accuracies) > 1 else 0
    color = '#2ecc71' if diff > 0 else '#e74c3c' if diff < 0 else '#95a5a6'
    axes[1].bar(['准确率差异'], [diff], color=color)
    axes[1].set_ylabel('准确率差异 (%)')
    axes[1].set_title(f'BiLSTM+Attention vs TextCNN\n{"+" if diff > 0 else ""}{diff:.2f}%')
    axes[1].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    
    plt.tight_layout()
    plt.savefig('prediction_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✓ 预测分析图已保存为 prediction_analysis.png")

def main():
    print("="*60)
    print("模型评估与可视化")
    print("="*60)
    
    try:
        models, results, test_loader, categories, device = load_data_and_models()
        
        print("\n1. 绘制训练曲线...")
        plot_training_curves(results)
        
        print("\n2. 绘制混淆矩阵...")
        for model_name, model in models.items():
            print(f"   正在绘制 {model_name}...")
            plot_confusion_matrix(model, model_name, test_loader, device, categories)
        
        print("\n3. 绘制模型对比图...")
        plot_model_comparison(results)
        
        print("\n4. 绘制预测分析图...")
        plot_predictions_analysis(results)
        
        print("\n" + "="*60)
        print("评估完成！生成的文件：")
        print("  - training_curves.png (训练曲线)")
        print("  - TextCNN_confusion_matrix.png (混淆矩阵)")
        print("  - BiLSTM_Attention_confusion_matrix.png (混淆矩阵)")
        print("  - model_comparison.png (模型对比)")
        print("  - prediction_analysis.png (预测分析)")
        print("="*60)
        
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()