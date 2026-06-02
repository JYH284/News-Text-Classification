# predict.py
import torch
import pickle
import jieba
from config import *
from models.text_cnn import TextCNN
from models.bilstm_attention import BiLSTM_Attention
from utils.preprocess import clean_text, tokenize

def load_model_and_vocab(model_name='TextCNN'):
    """
    加载词汇表、类别映射和指定的模型
    
    Args:
        model_name: 模型名称，可选 'TextCNN' 或 'BiLSTM_Attention'
    
    Returns:
        model: 加载好权重的 PyTorch 模型
        word2idx: 词汇表
        categories: 中文类别列表
    """
    # 1. 加载词汇表
    with open('saved_models/vocab.pkl', 'rb') as f:
        word2idx = pickle.load(f)
    
    # 2. 加载类别列表
    with open('saved_models/categories.pkl', 'rb') as f:
        categories = pickle.load(f)
    
    vocab_size = len(word2idx)
    num_classes = len(categories)
    
    # 3. 初始化模型
    if model_name == 'TextCNN':
        model = TextCNN(vocab_size, EMBEDDING_DIM, num_classes,
                        filter_sizes=FILTER_SIZES, num_filters=NUM_FILTERS, dropout=DROPOUT)
    else:
        model = BiLSTM_Attention(vocab_size, EMBEDDING_DIM, HIDDEN_DIM,
                                 num_classes, num_layers=2, dropout=DROPOUT)
    
    # 4. 加载训练好的权重
    model.load_state_dict(torch.load(f'saved_models/{model_name}_best.pth',
                                     map_location=torch.device('cpu')))
    model.eval()
    
    return model, word2idx, categories

def predict(text, model=None, word2idx=None, categories=None, model_name='TextCNN'):
    """
    预测单条文本的类别
    
    Args:
        text: 输入文本字符串
        model: 模型实例，若为 None 则自动加载
        word2idx: 词汇表，若为 None 则自动加载
        categories: 类别列表，若为 None 则自动加载
        model_name: 模型名称（仅当 model=None 时生效）
    
    Returns:
        predicted_category: 预测的中文类别
    """
    if model is None or word2idx is None or categories is None:
        model, word2idx, categories = load_model_and_vocab(model_name)
    
    # 预处理文本
    words = tokenize(clean_text(text))
    seq = [word2idx.get(word, word2idx['<UNK>']) for word in words]
    
    # 截断或填充到 MAX_SEQ_LEN
    if len(seq) > MAX_SEQ_LEN:
        seq = seq[:MAX_SEQ_LEN]
    else:
        seq += [word2idx['<PAD>']] * (MAX_SEQ_LEN - len(seq))
    
    input_tensor = torch.tensor([seq], dtype=torch.long)
    
    # 推理
    with torch.no_grad():
        if isinstance(model, BiLSTM_Attention):
            output, _ = model(input_tensor)
        else:
            output = model(input_tensor)
        pred_idx = output.argmax(dim=1).item()
    
    return categories[pred_idx]

def main():
    """命令行交互示例"""
    print("加载模型...")
    model, word2idx, categories = load_model_and_vocab(model_name='TextCNN')
    print(f"模型加载成功，支持类别：{categories}")
    
    while True:
        text = input("\n请输入新闻文本（输入 q 退出）：")
        if text.lower() == 'q':
            break
        if not text.strip():
            print("文本不能为空")
            continue
        pred = predict(text, model, word2idx, categories)
        print(f"预测类别：{pred}")

if __name__ == '__main__':
    main()