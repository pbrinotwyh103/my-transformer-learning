import torch.nn as nn
from src.layer_norm import LayerNorm
from src.attention import MultiHeadAttention
from src.feed_forward import PositionwiseFeedForward

class EncoderLayer(nn.Module):
    def __init__(self,d_model,ffn_hidden,n_head,drop_prob):
        super().__init__()
        self.attention=MultiHeadAttention(d_model=d_model,n_head=n_head)
        self.norm1=LayerNorm(d_model=d_model)
        self.dropout1=nn.Dropout(p=drop_prob)
        self.ffn=PositionwiseFeedForward(d_model=d_model,d_ff=ffn_hidden,drop_prob=drop_prob)
        self.norm2=LayerNorm(d_model=d_model)
        self.dropout2=nn.Dropout(p=drop_prob)

    def forward(self,x,mask=None,rope=None):
        residual=x
        x=self.attention(q=x,k=x,v=x,mask=mask,rope=rope)
        x=self.dropout1(x)
        x=self.norm1(x+residual)

        residual=x
        x=self.ffn(x)
        x=self.dropout2(x)
        x=self.norm2(x+residual)
        return x
    