import torch
from src.attention import MultiHeadAttention # <--- 改成导入这个新类
from config import device, d_model, n_heads  # <--- 从 config 导入参数

# 1. 模拟输入数据 (注意：现在的输入是 [Batch, Length, 512])
batch_size = 2
seq_len = 10
# d_model = 512 (从 config 来的)

x = torch.randn(batch_size, seq_len, d_model).to(device)

# 2. 造一个 Mask (Batch, 1, seq_len, seq_len)
mask = torch.ones(batch_size, 1, seq_len, seq_len).to(device)

# 3. 实例化 MultiHeadAttention
mha = MultiHeadAttention(d_model, n_heads).to(device)

# 4. 运行
# 自注意力(Self-Attention)就是 Q, K, V 都是它自己(x)
output = mha(q=x, k=x, v=x, mask=mask)

print(f"输入形状: {x.shape}")
print(f"输出形状: {output.shape}")

if x.shape == output.shape:
    print("测试通过！多头注意力模块把形状完美还原了。")
else:
    print("测试失败：形状变了。")