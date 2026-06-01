# models/bilstm_attention.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class Attention(nn.Module):
    """注意力机制模块"""
    
    def __init__(self, hidden_dim):
        super(Attention, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, lstm_output):
        """
        Args:
            lstm_output: [batch_size, seq_len, hidden_dim * 2]
        Returns:
            context: [batch_size, hidden_dim * 2]
            attn_weights: [batch_size, seq_len]
        """
        # 计算注意力权重 [batch_size, seq_len, 1]
        attn_weights = self.attention(lstm_output)
        attn_weights = F.softmax(attn_weights, dim=1)
        
        # 加权求和 [batch_size, hidden_dim * 2]
        context = torch.sum(lstm_output * attn_weights, dim=1)
        
        return context, attn_weights.squeeze(-1)


class BiLSTM_Attention(nn.Module):
    """
    BiLSTM + Attention 模型
    
    适用于文本分类任务，通过双向LSTM捕捉上下文信息，
    并使用注意力机制聚焦重要词语
    """
    
    def __init__(self, vocab_size, embedding_dim, hidden_dim, 
                 num_classes, num_layers=2, dropout=0.5):
        """
        Args:
            vocab_size: 词汇表大小
            embedding_dim: 词向量维度
            hidden_dim: LSTM隐藏层维度
            num_classes: 类别数量
            num_layers: LSTM层数
            dropout: Dropout比例
        """
        super(BiLSTM_Attention, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # 词嵌入层
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # 双向LSTM
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # 注意力机制
        self.attention = Attention(hidden_dim)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # 全连接层
        self.fc = nn.Linear(hidden_dim * 2, num_classes)
        
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 输入序列 [batch_size, seq_len]
        
        Returns:
            logits: [batch_size, num_classes]
            attn_weights: [batch_size, seq_len] 注意力权重（可选）
        """
        # 词嵌入 [batch_size, seq_len, embedding_dim]
        x = self.embedding(x)
        
        # BiLSTM输出 [batch_size, seq_len, hidden_dim * 2]
        lstm_output, (hidden, cell) = self.lstm(x)
        
        # 注意力机制 [batch_size, hidden_dim * 2]
        context, attn_weights = self.attention(lstm_output)
        
        # Dropout
        x = self.dropout(context)
        
        # 全连接分类
        logits = self.fc(x)
        
        return logits, attn_weights