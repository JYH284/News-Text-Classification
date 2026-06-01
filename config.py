# config.py
import os

# 数据参数
MAX_SEQ_LEN = 64          # 从128改为64
BATCH_SIZE = 32           # 从64改为32
MIN_WORD_FREQ = 2         # 从5改为2

# 模型参数
EMBEDDING_DIM = 64        # 从128改为64
HIDDEN_DIM = 128          # 从256改为128
NUM_CLASSES = 5           # 从10改为5
DROPOUT = 0.5

# 训练参数
EPOCHS = 10               # 从30改为10
LEARNING_RATE = 1e-3
PATIENCE = 5

# 设备配置
USE_GPU = False
DEVICE = 'cpu'