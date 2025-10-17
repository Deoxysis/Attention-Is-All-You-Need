from torch import nn
from .attention import MultiHeadAttention
from .feed_forward import FeedForward
from .pos_encoding import PositionalEncoding

class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff=2048, dropout=0.1):
        super(DecoderLayer, self).__init__()

        # 1. Masked self-attention
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        # 2. Encoder-decoder attention
        self.cross_attn = MultiHeadAttention(d_model, num_heads)
        # 3. Feed-forward network
        self.feed_forward = FeedForward(d_model, d_ff, dropout)

        # Layer norms and dropouts
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, x, enc_output, tgt_mask=None, src_mask=None):
        # Masked Self-Attention
        _x = self.self_attn(x, x, x, tgt_mask)
        x = x + self.dropout1(_x)
        x = self.norm1(x)

        # Encoder-Decoder Attention
        _x = self.cross_attn(x, enc_output, enc_output, src_mask)
        x = x + self.dropout2(_x)
        x = self.norm2(x)

        # Feed-Forward
        _x = self.feed_forward(x)
        x = x + self.dropout3(_x)
        x = self.norm3(x)

        return x
    
class Decoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_layers, num_heads, d_ff, max_len=5000, dropout=0.1):
        super(Decoder, self).__init__()

        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len)

        self.layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(d_model)

    def forward(self, tgt, enc_output, tgt_mask=None, src_mask=None):
        """
        tgt: target token indices (batch, tgt_len)
        enc_output: encoder output (batch, src_len, d_model)
        """
        x = self.embedding(tgt) * (self.embedding.embedding_dim ** 0.5)
        x = self.pos_encoding(x)

        for layer in self.layers:
            x = layer(x, enc_output, tgt_mask, src_mask)

        return self.norm(x)

