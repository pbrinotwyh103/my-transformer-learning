import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
import math

# 导入你写的模块
from src.rope import RotaryPositionalEmbedding, apply_rotary_pos_emb

def visualize_attention():
    print("🎨 正在生成 Attention 热力图...")
    
    # === 设置 ===
    SEQ_LEN = 100   # 句子长度设为 100，足够看清远距离效果
    HEAD_DIM = 64   # 假设每个头的维度是 64
    
    # === 1. 准备数据 ===
    # 我们构造全 1 的向量。
    # 为什么？因为如果 Q 和 K 都是 1，它们原本的点积应该是常数。
    # 此时任何数值的变化，都纯粹是由“位置编码”引起的！
    # Shape: [Batch=1, Head=1, Seq, Dim]
    q = torch.ones(1, 1, SEQ_LEN, HEAD_DIM)
    k = torch.ones(1, 1, SEQ_LEN, HEAD_DIM)

    # ==========================================
    # 实验 A: 绝对位置编码 (模拟标准 Transformer)
    # ==========================================
    # 标准 Sinusoidal 位置编码公式
    pe = torch.zeros(SEQ_LEN, HEAD_DIM)
    position = torch.arange(0, SEQ_LEN, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, HEAD_DIM, 2).float() * (-math.log(10000.0) / HEAD_DIM))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    
    # 在绝对位置编码中，是直接相加：x + pe
    q_abs = q + pe.unsqueeze(0).unsqueeze(0)
    k_abs = k + pe.unsqueeze(0).unsqueeze(0)
    
    # 计算 Attention Score (Q @ K^T)
    # Shape: [1, 1, Seq, Seq] -> Squeeze -> [Seq, Seq]
    attn_abs = (q_abs @ k_abs.transpose(-2, -1)).squeeze()

    # ==========================================
    # 实验 B: RoPE (使用你的代码！)
    # ==========================================
    # 初始化你的 RoPE 模块
    rope_module = RotaryPositionalEmbedding(d_model=HEAD_DIM, max_seq_len=SEQ_LEN)
    
    # 获取 cos, sin
    cos, sin = rope_module(q, SEQ_LEN)
    
    # 应用旋转！
    q_rope, k_rope = apply_rotary_pos_emb(q, k, cos, sin)
    
    # 计算 Attention Score
    attn_rope = (q_rope @ k_rope.transpose(-2, -1)).squeeze()

    # ==========================================
    # 3. 画图对比
    # ==========================================
    plt.figure(figsize=(16, 7))

    # --- 图 1: 绝对位置编码 ---
    plt.subplot(1, 2, 1)
    sns.heatmap(attn_abs.detach().numpy(), cmap="viridis", cbar=True)
    plt.title("Baseline: Absolute Position Embedding\n(Add PE)", fontsize=14)
    plt.xlabel("Key Position")
    plt.ylabel("Query Position")

    # --- 图 2: RoPE ---
    plt.subplot(1, 2, 2)
    # RoPE 的值域变化比较大，我们用 robust 的 scaling 来看相对趋势
    sns.heatmap(attn_rope.detach().numpy(), cmap="viridis", cbar=True)
    plt.title("RoPE: Rotary Position Embedding\n(Rotate Q & K)", fontsize=14)
    plt.xlabel("Key Position")
    plt.ylabel("Query Position")

    plt.tight_layout()
    plt.savefig("rope_visualization.png")
    print("✅ 完成！请查看生成的图片: rope_visualization.png")

if __name__ == "__main__":
    visualize_attention()