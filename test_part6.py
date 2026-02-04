import torch
from src.decoder import Decoder
from config import dec_voc_size, max_len, d_model, ffn_hidden, n_heads, n_layers, drop_prob, device

# 1. 模拟数据
batch_size = 2
src_len = 10   # 原文长度
trg_len = 15   # 译文长度

# 模拟 Encoder 的输出 (假设 Encoder 已经干完活了)
enc_output = torch.randn(batch_size, src_len, d_model).to(device)

# 模拟 Decoder 的输入 (目标语言的单词索引)
trg = torch.randint(0, dec_voc_size, (batch_size, trg_len)).to(device)

# 2. 模拟 Mask
# (这里先简单模拟形状，具体的 Mask 生成逻辑我们后面在 Transformer 主类里写)
trg_mask = torch.ones(batch_size, 1, trg_len, trg_len).to(device)
src_mask = torch.ones(batch_size, 1, 1, src_len).to(device)

# 3. 实例化 Decoder
decoder = Decoder(dec_voc_size, max_len, d_model, ffn_hidden, n_heads, n_layers, drop_prob, device).to(device)

# 4. 跑起来
# 它需要接收 Encoder 的劳动成果 enc_output
out = decoder(trg, enc_output, trg_mask, src_mask)

print(f"Decoder 输入 (单词ID): {trg.shape}")
print(f"Encoder 输出 (特征):   {enc_output.shape}")
print("--------------------------------")
print(f"Decoder 输出 (特征):   {out.shape}")

# 5. 检查
# 输出应该是 [2, 15, 512]，即保持译文的长度 (15)
if out.shape == (batch_size, trg_len, d_model):
    print("\n✅ Decoder 堆叠成功！")
    print("现在我们有了左膀(Encoder)右臂(Decoder)，只差最后合体了！")
else:
    print("\n❌ 形状不对，检查代码！")