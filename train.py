import torch
import torch.nn as nn
import torch.optim as optim
import time
import math
from src.transformer import Transformer
from src.dataset import get_dataloader
import config as conf

def train_epoch(model, iterator, optimizer, criterion, clip):
    model.train()
    epoch_loss = 0
    for i, (src, trg) in enumerate(iterator):
        src, trg = src.to(conf.device), trg.to(conf.device)
        optimizer.zero_grad()
        output = model(src, trg[:, :-1])
        output_dim = output.shape[-1]
        output = output.contiguous().view(-1, output_dim)
        trg_label = trg[:, 1:].contiguous().view(-1)
        loss = criterion(output, trg_label)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        epoch_loss += loss.item()
        if i % 50 == 0: print(f"   Step: {i} | Loss: {loss.item():.4f}")
    return epoch_loss / len(iterator)

def evaluate(model, iterator, criterion):
    model.eval()
    epoch_loss = 0
    with torch.no_grad():
        for i, (src, trg) in enumerate(iterator):
            src, trg = src.to(conf.device), trg.to(conf.device)
            output = model(src, trg[:, :-1])
            output_dim = output.shape[-1]
            loss = criterion(output.contiguous().view(-1, output_dim), trg[:, 1:].contiguous().view(-1))
            epoch_loss += loss.item()
    return epoch_loss / len(iterator)

def run():
    train_loader, valid_loader, de_vocab, en_vocab = get_dataloader(conf.batch_size)
    
    conf.src_vocab_size = len(de_vocab)
    conf.trg_vocab_size = len(en_vocab)
    conf.src_pad_idx = de_vocab["<pad>"]
    conf.trg_pad_idx = en_vocab["<pad>"]
    conf.trg_sos_idx = en_vocab["<sos>"]
    
    print(f"Start Training on {conf.device}! Vocab: DE={len(de_vocab)}, EN={len(en_vocab)}")
    
    model = Transformer(
        src_pad_idx=conf.src_pad_idx, trg_pad_idx=conf.trg_pad_idx, trg_sos_idx=conf.trg_sos_idx,
        enc_voc_size=conf.src_vocab_size, dec_voc_size=conf.trg_vocab_size,
        d_model=conf.d_model, n_head=conf.n_heads, max_len=conf.max_len,
        ffn_hidden=conf.ffn_hidden, n_layers=conf.n_layers, drop_prob=conf.drop_prob,
        device=conf.device
    ).to(conf.device)
    
    optimizer = optim.Adam(model.parameters(), lr=conf.learning_rate)
    criterion = nn.CrossEntropyLoss(ignore_index=conf.trg_pad_idx)
    best_valid_loss = float('inf')

    for epoch in range(conf.epochs):
        start_time = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, criterion, clip=1)
        valid_loss = evaluate(model, valid_loader, criterion)
        end_time = time.time()
        
        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            torch.save(model.state_dict(), 'transformer_best.pt')
        
        print(f'Epoch: {epoch+1:02} | Time: {int(end_time-start_time)}s')
        print(f'\tTrain Loss: {train_loss:.3f} | Val. Loss: {valid_loss:.3f} | Val. PPL: {math.exp(valid_loss):7.3f}')

if __name__ == '__main__':
    run()