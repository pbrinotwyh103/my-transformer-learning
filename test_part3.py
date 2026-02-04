import torch
from src.encoder_layer import EncoderLayer
from config import device, d_model, ffn_hidden, n_heads, drop_prob

# 1. 准备数据
batch_size = 2
seq_len = 10
x = torch.randn(batch_size, seq_len, d_model).to(device)

# 2. 准备 Mask (虽然这里不是真的 padding，但也模拟一下)
mask = torch.ones(batch_size, 1, seq_len, seq_len).to(device)

# 3. 实例化 EncoderLayer
layer = EncoderLayer(d_model, ffn_hidden, n_heads, drop_prob).to(device)

# 4. 跑一下
out = layer(x, mask=mask)

print(f"输入形状: {x.shape}")
print(f"输出形状: {out.shape}")

# 5. 简单验证
if x.shape == out.shape:
    print("\n✅ EncoderLayer 测试通过！形状保持不变，这是最关键的。")
    print("这意味着我们可以像叠罗汉一样，把这个 Layer 叠 N 层！")
else:
    print("\n❌ 形状变了，没法堆叠了！")