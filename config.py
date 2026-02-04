import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 这些参数会被 train.py 根据数据动态覆盖，先占位
src_vocab_size = 100 
trg_vocab_size = 100 
src_pad_idx = 0
trg_pad_idx = 0
trg_sos_idx = 2

# === 模型超参数 (适合 3090/4090) ===
batch_size = 128
d_model = 512
n_heads = 8
n_layers = 3        # 3层够用了，跑得快
ffn_hidden = 2048
drop_prob = 0.1
max_len = 100

epochs = 15         # 跑15轮
learning_rate = 0.0005