import math
import torch
import torch.nn.functional as F
import torch.nn as nn

def scaled_dot_product_attention(query, key, value, mask=None, dropout=None):
    """
    query, key, value: tensors of shape (batch, seq_len, d_k)
    mask: None or tensor broadcastable to (batch, seq_len, seq_len)
          mask should be boolean where True means "mask out"
    dropout: nn.Dropout instance or None
    Returns:
        output: (batch, seq_len, d_k)
        attn: (batch, seq_len, seq_len) attention weights
    """
    d_k = query.size(-1) #get the size of the last dimension of tensor, which is the vector length

    # take the dot product of query with every key transposed and scale by d_k to shorten
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

    if mask is not None:
        # mask True -> we set to a large negative value so softmax tends to 0
        scores = scores.masked_fill(mask, -1e9)

    # stable softmax already handled by PyTorch
    attn = F.softmax(scores, dim=-1)

    if dropout is not None:
        attn = dropout(attn)

    output = torch.matmul(attn, value)  # (batch, seq_q, d_k)
    return output, attn

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0, f"d_model={d_model} not divisible by num_heads={num_heads}"
        self.d_k = d_model // num_heads
        self.num_heads = num_heads

        # 4 linear layers: Q, K, V, and output projection
        # create learnabld weight matrices
        self.linear_q = nn.Linear(d_model, d_model)
        self.linear_k = nn.Linear(d_model, d_model)
        self.linear_v = nn.Linear(d_model, d_model)
        self.linear_out = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):
        """
        query, key, value: (batch, seq_len, d_model)
        mask: (batch, seq_len, seq_len) or None
        """
        batch_size = query.size(0)

        # Linear projections and split into heads
        # After view: (batch, num_heads, seq_len, d_k)
        def transform(x, linear):
            #(batch, seq_len, d_model) → (batch, seq_len, num_heads, d_k)
            return linear(x).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        # swap so heads come first
        Q = transform(query, self.linear_q)
        K = transform(key, self.linear_k)
        V = transform(value, self.linear_v)

        # Apply attention on all heads in parallel
        # Mask must be broadcastable to (batch, num_heads, seq_len, seq_len)
        if mask is not None:
            mask = mask.unsqueeze(1)
        out, attn = scaled_dot_product_attention(Q, K, V, mask, self.dropout)

        #Concatenate heads, flatten last two dimensions, contiguous memory may be needed after transpose
        out = out.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.d_k)

        #Final linear projection
        return self.linear_out(out)