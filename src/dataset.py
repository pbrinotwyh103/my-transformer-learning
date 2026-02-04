import torch
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from datasets import load_dataset
from collections import Counter
import spacy
from config import src_pad_idx, trg_pad_idx, max_len

# === 1. 手动实现精简版 Vocab ===
class Vocab:
    def __init__(self, counter, min_freq=1, specials=None):
        self.stoi = {}
        self.itos = {}
        self.specials = specials if specials else []
        idx = 0
        for s in self.specials:
            self.stoi[s] = idx
            self.itos[idx] = s
            idx += 1
        for word, count in counter.items():
            if count >= min_freq:
                self.stoi[word] = idx
                self.itos[idx] = word
                idx += 1
        self.unk_index = self.stoi.get("<unk>")
        
    def __len__(self): return len(self.stoi)
    def __getitem__(self, token): return self.stoi.get(token, self.unk_index)

# === 2. 加载分词器 ===
try:
    spacy_de = spacy.load("de_core_news_sm")
    spacy_en = spacy.load("en_core_web_sm")
except OSError:
    print("Download Spacy models...")
    import os
    os.system("python -m spacy download de_core_news_sm")
    os.system("python -m spacy download en_core_web_sm")
    spacy_de = spacy.load("de_core_news_sm")
    spacy_en = spacy.load("en_core_web_sm")

def tokenize_de(text): return [tok.text for tok in spacy_de.tokenizer(text)]
def tokenize_en(text): return [tok.text for tok in spacy_en.tokenizer(text)]

def build_vocabulary(dataset):
    print("正在构建词表...")
    de_counter = Counter()
    en_counter = Counter()
    for item in dataset:
        de_counter.update(tokenize_de(item['de']))
        en_counter.update(tokenize_en(item['en']))
    
    de_vocab = Vocab(de_counter, min_freq=2, specials=["<unk>", "<pad>", "<sos>", "<eos>"])
    en_vocab = Vocab(en_counter, min_freq=2, specials=["<unk>", "<pad>", "<sos>", "<eos>"])
    return de_vocab, en_vocab

def data_process(item, de_vocab, en_vocab):
    de_ids = torch.tensor([de_vocab[token] for token in tokenize_de(item['de'])][:max_len-2], dtype=torch.long)
    en_ids = torch.tensor([en_vocab[token] for token in tokenize_en(item['en'])][:max_len-2], dtype=torch.long)
    
    src = torch.cat([torch.tensor([de_vocab["<sos>"]]), de_ids, torch.tensor([de_vocab["<eos>"]])])
    trg = torch.cat([torch.tensor([en_vocab["<sos>"]]), en_ids, torch.tensor([en_vocab["<eos>"]])])
    return src, trg

def get_dataloader(batch_size):
    print("正在下载/加载 Multi30k...")
    dataset = load_dataset("bentrevett/multi30k")
    train_data, valid_data = dataset['train'], dataset['validation']
    
    de_vocab, en_vocab = build_vocabulary(train_data)
    
    def collate_fn(batch):
        src_batch, trg_batch = [], []
        for item in batch:
            s, t = data_process(item, de_vocab, en_vocab)
            src_batch.append(s)
            trg_batch.append(t)
        src_batch = pad_sequence(src_batch, padding_value=src_pad_idx, batch_first=True)
        trg_batch = pad_sequence(trg_batch, padding_value=trg_pad_idx, batch_first=True)
        return src_batch, trg_batch

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=0)
    valid_loader = DataLoader(valid_data, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0)
    
    return train_loader, valid_loader, de_vocab, en_vocab