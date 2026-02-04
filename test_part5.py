import torch
from src.decoder_layer import DecoderLayer
from config import device, d_model, ffn_hidden, n_heads, drop_prob

# 1. 模拟数据
batch_size = 2
src_len = 10  # 原文长度 (比如中文)
trg_len = 15  # 译文长度 (比如英文)

# 模拟 Decoder 输入 ("I love")
dec_input = torch.randn(batch_size, trg_len, d_model).to(device)
# 模拟 Encoder 输出 (处理完的 "我 爱 AI")
enc_output = torch.randn(batch_size, src_len, d_model).to(device)

# 2. 模拟 Mask (这里简化处理，全设为1)
trg_mask = torch.ones(batch_size, 1, trg_len, trg_len).to(device) # 三角掩码
src_mask = torch.ones(batch_size, 1, 1, src_len).to(device)       # Padding掩码

# 3. 实例化
layer = DecoderLayer(d_model, ffn_hidden, n_heads, drop_prob).to(device)

# 4. 运行
# 注意：它需要同时接收 dec_input 和 enc_output
out = layer(dec=dec_input, enc=enc_output, trg_mask=trg_mask, src_mask=src_mask)

print(f"Decoder输入形状: {dec_input.shape}")
print(f"Encoder输出形状: {enc_output.shape}")
print("--------------------------------")
print(f"Layer输出形状:   {out.shape}")

# 5. 验证
# 输出的长度应该遵循 Decoder 的长度 (trg_len)，而不是 Encoder 的长度
if out.shape == (batch_size, trg_len, d_model):
    print("\n✅ DecoderLayer 测试通过！")
    print("它成功地结合了原文信息(len=10)和译文信息(len=15)，并输出了译文节奏的结果。")
else:
    print("\n❌ 形状错了！")