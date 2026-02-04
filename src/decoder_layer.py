import torch.nn as nn
from src.layer_norm import LayerNorm
from src.attention import MultiHeadAttention
from src.feed_forward import PositionwiseFeedForward

class DecoderLayer(nn.Module):
    def __init__(self,d_model,ffn_hidden,n_head,drop_prob):
        super().__init__()
        self.self_attention=MultiHeadAttention(d_model=d_model,n_head=n_head)
        self.norm1=LayerNorm(d_model=d_model)
        self.dropout1=nn.Dropout(p=drop_prob)

        self.enc_dec_attention=MultiHeadAttention(d_model=d_model,n_head=n_head)
        self.norm2=LayerNorm(d_model=d_model)
        self.dropout2=nn.Dropout(p=drop_prob)

        self.ffn=PositionwiseFeedForward(d_model=d_model,d_ff=ffn_hidden,drop_prob=drop_prob)
        self.norm3=LayerNorm(d_model=d_model)
        self.dropout3=nn.Dropout(p=drop_prob)

    def forward(self,dec,enc,trg_mask,src_mask,rope=None):
        residual=dec
        x=self.self_attention(q=dec,k=dec,v=dec,mask=trg_mask)
        x=self.dropout1(x)
        x=self.norm1(x+residual)

        if enc is not None:
            residual=x
            x=self.enc_dec_attention(q=x,k=enc,v=enc,mask=src_mask,rope=None)
            x=self.dropout2(x)
            x=self.norm2(x+residual)

        residual=x
        x=self.ffn(x)
        x=self.dropout3(x)
        x=self.norm3(x+residual)
        
        return x
        