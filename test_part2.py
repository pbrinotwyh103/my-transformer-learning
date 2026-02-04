import torch
from src.layer_norm import LayerNorm
from src.feed_forward import PositionwiseFeedForward
from config import device, d_model, ffn_hidden, drop_prob

# 1. 造点假数据 [Batch=2, Len=10, Dim=512]
x = torch.randn(2, 10, d_model).to(device)

print(f"输入形状: {x.shape}")
print("-------------------")

# --- 测试 LayerNorm ---
ln = LayerNorm(d_model).to(device)
out_ln = ln(x)
print(f"LayerNorm 输出形状: {out_ln.shape}")
print(f"LayerNorm 均值(约等于0): {out_ln.mean().item():.4f}")
print(f"LayerNorm 方差(约等于1): {out_ln.var().item():.4f}")
print("-------------------")

# --- 测试 FeedForward ---
ffn = PositionwiseFeedForward(d_model, ffn_hidden, drop_prob).to(device)
out_ffn = ffn(x)
print(f"FFN 输出形状: {out_ffn.shape}")

if x.shape == out_ln.shape == out_ffn.shape:
    print("\n✅ 测试通过！所有的积木块形状都吻合，可以组装 Encoder 了！")
else:
    print("\n❌ 测试失败，形状变了。")