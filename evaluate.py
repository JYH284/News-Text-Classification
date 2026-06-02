# evaluate.py - 适配真实数据版本（修正标签处理）
import os
import torch
import pickle
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
from torch.utils.data import DataLoader

from config import *
from models.text_cnn import TextCNN
from models.bilstm_attention import BiLSTM_Attention
from utils.preprocess import text_to_sequence, NewsDataset

# 设置中文字体（用于绘图）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

def load_data_and_models():
    """加载真实测试数据、词汇表、模型和类别"""
    device = torch.device(DEVICE)

    # 1. 加载词汇表
    with open('saved_models/vocab.pkl', 'rb') as f:
        word2idx = pickle.load(f)

    # 2. 加载训练结果（包含历史记录和测试准确率）
    with open('saved_models/results.pkl', 'rb') as f:
        results = pickle.load(f)

    # 3. 加载类别名称（中文列表，顺序与训练时的标签映射一致）
    with open('saved_models/categories.pkl', 'rb') as f:
        categories = pickle.load(f)
    num_classes = len(categories)
    # 构建中文标签到数字索引的映射
    label2idx = {label: idx for idx, label in enumerate(categories)}

    vocab_size = len(word2idx)

    # 4. 加载真实的测试数据（THUCNews，标签为中文）
    print("加载真实测试数据...")
    test_texts, test_labels = [], []
    with open(TEST_PATH, 'r', encoding='utf-8-sig') as f:  # 使用 utf-8-sig 避免 BOM
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split('\t')
            if len(parts) != 2:
                continue
            label, text = parts
            # 将中文标签转换为数字索引
            if label in label2idx:
                test_texts.append(text)
                test_labels.append(label2idx[label])
            else:
                # 如果出现未知标签，跳过（理论上不应该）
                print(f"警告：未知标签 '{label}'，已跳过")
                continue

    # 5. 使用预处理模块创建 Dataset 和 DataLoader
    test_dataset = NewsDataset(test_texts, test_labels, word2idx, MAX_SEQ_LEN)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 6. 加载训练好的模型
    models = {}
    for model_name in results.keys():
        if model_name == 'TextCNN':
            model = TextCNN(vocab_size, EMBEDDING_DIM, num_classes,
                            filter_sizes=FILTER_SIZES, num_filters=NUM_FILTERS, dropout=DROPOUT)
        else:  # BiLSTM_Attention
            model = BiLSTM_Attention(vocab_size, EMBEDDING_DIM, HIDDEN_DIM,
                                     num_classes, num_layers=2, dropout=DROPOUT)

        # 加载最佳权重
        model.load_state_dict(torch.load(f'saved_models/{model_name}_best.pth',
                                         map_location=torch.device('cpu')))
        model = model.to(device)
        model.eval()
        models[model_name] = model

    return models, results, test_loader, categories, device

# ========== 下面的绘图函数完全不变 ==========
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
    print("训练曲线已保存为 training_curves.png")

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

    print(f"{model_name} 混淆矩阵已保存")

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
    print("模型对比图已保存为 model_comparison.png")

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
    print("预测分析图已保存为 prediction_analysis.png")

def main():
    print("="*60)
    print("模型评估与可视化 (基于真实测试数据)")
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