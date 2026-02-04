import torch
import torch.nn as nn
from src.encoder import Encoder
from src.decoder import Decoder
from src.rope import RotaryPositionalEmbedding

class ZeroEmbedding(nn.Module):
    def forward(self,x):
        return 0

class Transformer(nn.Module):
    def __init__(self,src_pad_idx,trg_pad_idx,trg_sos_idx,enc_voc_size,dec_voc_size,d_model,n_head,max_len,ffn_hidden,n_layers,drop_prob,device,use_rope=False):
        super().__init__()
        self.src_pad_idx=src_pad_idx
        self.trg_pad_idx=trg_pad_idx
        self.trg_sos_idx=trg_sos_idx
        self.device=device
        self.use_rope=use_rope
        self.encoder=Encoder(d_model=d_model,
                             n_head=n_head,
                             enc_voc_size=enc_voc_size,
                             max_len=max_len,
                             n_layers=n_layers,
                             drop_prob=drop_prob,
                             device=device,
                             ffn_hidden=ffn_hidden)
        self.decoder=Decoder(dec_voc_size=dec_voc_size,
                             max_len=max_len,
                             d_model=d_model,
                             ffn_hidden=ffn_hidden,
                             n_head=n_head,
                             n_layers=n_layers,
                             drop_prob=drop_prob,
                             device=device)
        self.projection=nn.Linear(d_model,dec_voc_size)

        if use_rope:
            self.encoder.emb.pos_emb=ZeroEmbedding()
            self.decoder.emb.pos_emb=ZeroEmbedding()
            self.rope_module=RotaryPositionalEmbedding(d_model//n_head,max_len)
            print(">>> [System] RoPE Enabled! Absolute Position Embedding removed.")
        else:
            print(">>> [System] Standard Transformer (Absolute PE).")

    def make_src_mask(self,src):
        src_mask=(src!=self.src_pad_idx).unsqueeze(1).unsqueeze(2)
        return src_mask
    
    def make_trg_mask(self,trg):
        trg_pad_mask=(trg!=self.trg_pad_idx).unsqueeze(1).unsqueeze(2)
        trg_len=trg.shape[1]
        trg_sub_mask=torch.tril(torch.ones((trg_len,trg_len),device=self.device)).bool()
        trg_mask=trg_pad_mask&trg_sub_mask
        return trg_mask
    
    def forward(self,src,trg):
        src_mask=self.make_src_mask(src)
        trg_mask=self.make_trg_mask(trg)

        rope_src=None
        rope_trg=None
        if self.use_rope:
            rope_src=self.rope_module(src,src.shape[1])
            rope_trg=self.rope_module(trg,trg.shape[1])

        enc_src=self.encoder(src,src_mask,rope=rope_src)
        output=self.decoder(trg,enc_src,trg_mask,src_mask,rope=rope_trg)
        output=self.projection(output)
        return output