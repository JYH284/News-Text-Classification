# models/text_cnn.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class TextCNN(nn.Module):
    """
    TextCNN模型 - 用于文本分类的卷积神经网络
    
    论文: Convolutional Neural Networks for Sentence Classification (Kim, 2014)
    """
    
    def __init__(self, vocab_size, embedding_dim, num_classes, 
                 filter_sizes=[3, 4, 5], num_filters=100, dropout=0.5):
        """
        Args:
            vocab_size: 词汇表大小
            embedding_dim: 词向量维度
            num_classes: 类别数量
            filter_sizes: 卷积核大小列表
            num_filters: 每种卷积核的数量
            dropout: Dropout比例
        """
        super(TextCNN, self).__init__()
        
        # 词嵌入层
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # 多个卷积层
        self.convs = nn.ModuleList([
            nn.Conv2d(1, num_filters, (fs, embedding_dim))
            for fs in filter_sizes
        ])
        
        # Dropout层
        self.dropout = nn.Dropout(dropout)
        
        # 全连接层
        self.fc = nn.Linear(len(filter_sizes) * num_filters, num_classes)
        
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 输入序列 [batch_size, seq_len]
        
        Returns:
            logits: [batch_size, num_classes]
        """
        # 词嵌入 [batch_size, seq_len, embedding_dim]
        x = self.embedding(x)
        # 添加通道维度 [batch_size, 1, seq_len, embedding_dim]
        x = x.unsqueeze(1)
        
        conv_outputs = []
        for conv in self.convs:
            # 卷积 [batch_size, num_filters, seq_len - filter_size + 1, 1]
            conv_out = F.relu(conv(x))
            # 全局最大池化，输出形状 [batch_size, num_filters, 1, 1]
            pool_out = F.max_pool2d(conv_out, (conv_out.size(2), 1))
            # 展平为 [batch_size, num_filters]（使用 view 兼容 batch_size=1）
            pool_out = pool_out.view(pool_out.size(0), -1)
            conv_outputs.append(pool_out)
        
        # 拼接所有卷积核的输出 [batch_size, num_filters * len(filter_sizes)]
        x = torch.cat(conv_outputs, dim=1)
        
        # Dropout
        x = self.dropout(x)
        
        # 全连接分类
        logits = self.fc(x)
        
        return logits