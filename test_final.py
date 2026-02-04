import torch
import torch.nn as nn
from src.transformer import Transformer
from config import (
    src_pad_idx, trg_pad_idx, trg_sos_idx, enc_voc_size, dec_voc_size, 
    d_model, n_heads, max_len, ffn_hidden, n_layers, drop_prob, device
)

def test_model():
    # 1. 模拟输入数据
    # src: Batch=2, Len=10. 假设后面全是 pad (索引1)
    # 比如: [5, 24, 8, 1, 1, 1...]
    src = torch.tensor([
        [1, 5, 6, 4, 3, 9, 5, 2, 0, 1], 
        [1, 8, 7, 3, 4, 5, 6, 7, 2, 1]
    ]).to(device)
    
    # trg: Batch=2, Len=12. 假设是 Shifted Right 的输入
    trg = torch.tensor([
        [1, 7, 4, 3, 5, 9, 2, 0, 1, 1, 1, 1], 
        [1, 5, 6, 2, 4, 7, 6, 2, 2, 1, 1, 1]
    ]).to(device)

    # 2. 实例化模型
    model = Transformer(
        src_pad_idx=src_pad_idx,
        trg_pad_idx=trg_pad_idx,
        trg_sos_idx=trg_sos_idx,
        enc_voc_size=enc_voc_size,
        dec_voc_size=dec_voc_size,
        d_model=d_model,
        n_head=n_heads,
        max_len=max_len,
        ffn_hidden=ffn_hidden,
        n_layers=n_layers,
        drop_prob=drop_prob,
        device=device
    ).to(device)

    # 3. 运行 Forward
    out = model(src, trg)

    print(f"Source 形状: {src.shape}")
    print(f"Target 形状: {trg.shape}")
    print(f"Output 形状: {out.shape}")

    # 4. 验证结果
    # 输出应该是 [batch_size, trg_len, dec_voc_size]
    expected_shape = (2, 12, dec_voc_size)
    
    if out.shape == expected_shape:
        print("\n🎉🎉🎉 恭喜！Transformer 模型构建完成！🎉🎉🎉")
        print(f"最终输出是一个概率分布表，大小为 {dec_voc_size} (词表大小)")
    else:
        print(f"\n❌ 形状不对，应该是 {expected_shape}，但得到了 {out.shape}")

if __name__ == "__main__":
    test_model()