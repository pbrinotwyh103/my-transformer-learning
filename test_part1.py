import torch
from src.embedding import TransformerEmbedding
from config import device, d_model, max_len, drop_prob

# 假装词表里有 100 个词
vocab_size = 100

# 实例化模块
emb_layer = TransformerEmbedding(vocab_size, d_model, max_len, drop_prob, device)
emb_layer = emb_layer.to(device)  

# 搞一个假数据：2句话，每句 10 个词，单词ID在 0-99 之间
x = torch.randint(0, 100, (2, 10)).to(device)

# 跑！
output = emb_layer(x)

print(f"输入尺寸: {x.shape}")    # 应该是 [2, 10]
print(f"输出尺寸: {output.shape}") # 应该是 [2, 10, 512]
print("第一步：Embedding 模块测试通过！")