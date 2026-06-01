# predict.py
import torch
import pickle
import jieba
from config import *
from models.text_cnn import TextCNN
from models.bilstm_attention import BiLSTM_Attention
from utils.preprocess import clean_text, text_to_sequence

def load_model_and_vocab():
    """加载训练好的模型和词汇表"""
    # 加载词汇表
    with open('saved_models/vocab.pkl', 'rb') as f:
        word2idx = pickle.load(f)
    
    # 加载结果获取最佳模型名称
    with open('saved_models/results.pkl', 'rb') as f:
        results = pickle.load(f)
    