import torch
import torch.nn as nn

class RotaryPositionalEmbedding(nn.Module):
    def __init__(self,d_model,max_seq_len=5000):
        super().__init__()
        inv_freq=1.0/(10000**(torch.arange(0,d_model,2).float()/d_model))
        t=torch.arange(max_seq_len,dtype=torch.float)
        freqs=torch.outer(t,inv_freq)
        emb=torch.cat((freqs,freqs),dim=-1)
        self.register_buffer('cos_cached',emb.cos()[None,None,:,:])
        self.register_buffer('sin_cached',emb.sin()[None,None,:,:])
    
    def forward(self,x,seq_len=None):
        if seq_len>self.cos_cached.shape[2]:
            seq_len=self.cos_cached.shape[2]
        return (
            self.cos_cached[:,:,:seq_len,...].to(x.device),
            self.sin_cached[:,:,:seq_len,...].to(x.device)
        )
    
def rotate_half(x):
    x1,x2=x.chunk(2,dim=-1)
    return torch.cat((-x2,x1),dim=-1)

def apply_rotary_pos_emb(q,k,cos,sin):
    q_embed=(q*cos)+(rotate_half(q)*sin)
    k_embed=(k*cos)+(rotate_half(k)*sin)
    return q_embed,k_embed

    