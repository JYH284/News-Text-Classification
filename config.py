# config.py
import os

# ---------- 数据路径 ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data', 'cnews')
TRAIN_PATH = os.path.join(DATA_DIR, 'cnews.train.txt')
VAL_PATH = os.path.join(DATA_DIR, 'cnews.val.txt')
TEST_PATH = os.path.join(DATA_DIR, 'cnews.test.txt')

# ---------- 数据参数 ----------
MAX_SEQ_LEN = 64          # 句子最大长度（可调）
MIN_WORD_FREQ = 3         # 最小词频（过滤低频词）
BATCH_SIZE = 64

# ---------- 模型参数 ----------
NUM_CLASSES = 10          # THUCNews子集有10个类别
EMBEDDING_DIM = 100       # 词向量维度
HIDDEN_DIM = 128          # LSTM隐藏层维度
FILTER_SIZES = [2, 3, 4]  # TextCNN卷积核尺寸
NUM_FILTERS = 128
DROPOUT = 0.5

# ---------- 训练参数 ----------
EPOCHS = 20
LEARNING_RATE = 1e-3
PATIENCE = 3              # 早停耐心值
USE_GPU = False           # 根据你的机器设置，如果有GPU可改为True
DEVICE = 'cuda' if USE_GPU else 'cpu'