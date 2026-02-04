import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import time
import os

# 导入你的模型和配置
from src.transformer import Transformer
from src.dataset import get_dataloader # 假设你有这个数据加载函数
import config as conf # 假设你有 config.py

# === 实验设置 ===
N_EPOCHS = 10         # 跑 10 轮看趋势就够了，不用跑太久
PRINT_STEP = 10       # 每 10 个 batch 记录一次 loss
SAVE_FIG_NAME = "rope_vs_baseline.png"

def train_model(use_rope, train_loader, de_vocab, en_vocab):
    """
    通用的训练函数
    use_rope: True (RoPE) / False (Baseline)
    """
    model_name = "RoFormer (RoPE)" if use_rope else "Baseline (Abs PE)"
    print(f"\n{'='*40}")
    print(f"🔥 开始训练: {model_name}")
    print(f"{'='*40}")

    # 1. 动态获取配置参数
    # (这里直接用你 config.py 里的参数，或者从 vocab 获取)
    src_pad_idx = de_vocab['<pad>']
    trg_pad_idx = en_vocab['<pad>']
    trg_sos_idx = en_vocab['<sos>']
    enc_voc_size = len(de_vocab)
    dec_voc_size = len(en_vocab)
    
    # 2. 初始化模型
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = Transformer(
        src_pad_idx=src_pad_idx,
        trg_pad_idx=trg_pad_idx,
        trg_sos_idx=trg_sos_idx,
        enc_voc_size=enc_voc_size,
        dec_voc_size=dec_voc_size,
        d_model=conf.d_model,
        n_head=conf.n_heads,
        max_len=conf.max_len,
        ffn_hidden=conf.ffn_hidden,
        n_layers=conf.n_layers,
        drop_prob=conf.drop_prob,
        device=device,
        use_rope=use_rope  # <--- 关键开关！
    ).to(device)

    # 3. 优化器 & Loss
    optimizer = optim.Adam(model.parameters(), lr=0.0005)
    criterion = nn.CrossEntropyLoss(ignore_index=trg_pad_idx)

    # 4. 训练循环
    model.train()
    loss_history = []
    
    start_time = time.time()
    
    for epoch in range(N_EPOCHS):
        epoch_loss = 0
        batch_count = 0
        
        for i, (src, trg) in enumerate(train_loader):
            src, trg = src.to(device), trg.to(device)

            optimizer.zero_grad()
            
            # Forward (注意：trg 输入要去掉最后一个词)
            output = model(src, trg[:, :-1])
            
            # Reshape for loss calculation
            output_dim = output.shape[-1]
            output = output.contiguous().view(-1, output_dim)
            trg_label = trg[:, 1:].contiguous().view(-1) # label 去掉第一个词 <sos>
            
            loss = criterion(output, trg_label)
            loss.backward()
            
            # 梯度裁剪 (防止梯度爆炸)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            
            epoch_loss += loss.item()
            
            # 记录细粒度的 Loss 以便画图更平滑
            if i % PRINT_STEP == 0:
                loss_history.append(loss.item())

        avg_loss = epoch_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{N_EPOCHS} | Loss: {avg_loss:.4f} | Time: {time.time()-start_time:.1f}s")
        start_time = time.time()

    return loss_history

def main():
    # 1. 准备数据
    print("正在加载数据...")
    # 这里的 batch_size 越大，每个 Epoch 的步数越少
    train_loader, valid_loader, de_vocab, en_vocab = get_dataloader(batch_size=128)
    
    # 2. 训练 Baseline (不带 RoPE)
    loss_baseline = train_model(False, train_loader, de_vocab, en_vocab)
    
    # 3. 训练 RoPE (带 RoPE)
    loss_rope = train_model(True, train_loader, de_vocab, en_vocab)
    
    # 4. 画图对比 (修改了这里！)
    print(f"\n正在绘图，保存为 {SAVE_FIG_NAME} ...")
    plt.figure(figsize=(10, 6))
    
    # === ✂️ 核心修改：计算要跳过多少个点 ===
    # 我们根据 loader 的长度和 PRINT_STEP 计算出一个 Epoch 大概有多少个记录点
    # len(train_loader) 是总 batch 数
    # PRINT_STEP 是每多少个 batch 记录一次
    points_per_epoch = len(train_loader) // PRINT_STEP
    
    # 这里我们设置跳过 第1个 Epoch (Epoch 0)
    # 如果你觉得还不够，可以乘以 2，跳过前两个 Epoch
    skip_idx = points_per_epoch * 1 
    
    # 截取数据 (确保不越界)
    if skip_idx < len(loss_baseline):
        sliced_baseline = loss_baseline[skip_idx:]
        sliced_rope = loss_rope[skip_idx:]
        
        # 生成对应的 X 轴坐标 (让横坐标显示的步数是对的)
        x_axis = range(skip_idx, len(loss_baseline))
        
        # 画图
        plt.plot(x_axis, sliced_baseline, label='Baseline (Abs PE)', color='gray', alpha=0.6, linestyle='--')
        plt.plot(x_axis, sliced_rope, label='RoFormer (RoPE)', color='orange', linewidth=2)
        
        print(f"提示：已隐藏前 {skip_idx} 个记录点 (Epoch 0)，以便更清晰地展示后期差异。")
    else:
        # 万一训练轮数太少不够切，就还是画全部
        plt.plot(loss_baseline, label='Baseline', color='gray', linestyle='--')
        plt.plot(loss_rope, label='RoPE', color='orange')
    
    plt.title('Training Loss Comparison (After Epoch 0)')
    plt.xlabel(f'Steps (x{PRINT_STEP})')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 保存图片
    plt.savefig(SAVE_FIG_NAME)
    print("✅ 完成！请下载 rope_vs_baseline.png 查看结果！")

if __name__ == '__main__':
    # 安装 matplotlib (如果你还没装)
    os.system("pip install matplotlib > /dev/null 2>&1")
    main()