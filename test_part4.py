import torch
from src.encoder import Encoder
from config import enc_voc_size, max_len, d_model, ffn_hidden, n_heads, n_layers, drop_prob, device

# 1. 模拟输入数据 (Batch=2, Len=10 的单词ID)
# 范围是 0~enc_voc_size
x = torch.randint(0, enc_voc_size, (2, 10)).to(device)

# 2. 模拟 Mask
mask = torch.ones(2, 1, 10, 10).to(device)

# 3. 实例化完整的 Encoder (这就相当于半个 Transformer 了)
encoder = Encoder(enc_voc_size, max_len, d_model, ffn_hidden, n_heads, n_layers, drop_prob, device).to(device)

# 4. 运行
out = encoder(x, mask)

print(f"输入 (单词ID): {x.shape}")
print(f"输出 (语义特征): {out.shape}")

# 5. 检查参数量 (看看模型大不大)
total_params = sum(p.numel() for p in encoder.parameters())
print(f"Encoder 总参数量: {total_params:,}")

if x.shape[0] == out.shape[0] and x.shape[1] == out.shape[1] and out.shape[2] == d_model:
    print("\n✅ Encoder 构建成功！半壁江山已定！")
else:
    print("\n❌ 形状不对，检查一下代码。")