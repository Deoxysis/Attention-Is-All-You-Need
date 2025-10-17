import torch.nn as nn
from .attention import MultiHeadAttention
from .feed_forward import FeedForward
from .pos_encoding import PositionalEncoding

class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff=2048, dropout=0.1):
        super(EncoderLayer, self).__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads) #attention
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        #normalize
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Multi-head self-attention
        attn_output = self.self_attn(x, x, x, mask)
        x = x + self.dropout1(attn_output) #residual connection
        x = self.norm1(x)

        # Feed-forward network
        ff_output = self.feed_forward(x)
        x = x + self.dropout2(ff_output)  #residual
        x = self.norm2(x)

        return x

#layer norm is important for faster convergence and stable gradients (rescaling after each step)

class Encoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_layers, num_heads, d_ff, max_len=5000, dropout=0.1):
        super(Encoder, self).__init__()

        # Embedding layer converts tokens to vectors
        self.embedding = nn.Embedding(vocab_size, d_model)

        # Positional encoding gives each token a position identity
        self.pos_encoding = PositionalEncoding(d_model, max_len)

        # Stack of identical encoder layers
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

        # Final normalization for stability
        self.norm = nn.LayerNorm(d_model)

    def forward(self, src, mask=None):
        """
        src: (batch_size, seq_len)
        mask: (batch_size, 1, 1, seq_len) or None
        """
        # Convert token indices → embeddings
        x = self.embedding(src) * (self.embedding.embedding_dim ** 0.5)

        # Add positional encoding
        x = self.pos_encoding(x)

        # Pass through all encoder layers
        for layer in self.layers:
            x = layer(x, mask)

        # Final layer normalization
        return self.norm(x)