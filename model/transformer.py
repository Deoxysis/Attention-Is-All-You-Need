import torch.nn as nn
from .encoder import Encoder
from .decoder import Decoder

class Transformer(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, d_model=512, num_layers=6,
                 num_heads=8, d_ff=2048, max_len=5000, dropout=0.1):
        super(Transformer, self).__init__()

        self.encoder = Encoder(src_vocab, d_model, num_layers, num_heads, d_ff, max_len, dropout)
        self.decoder = Decoder(tgt_vocab, d_model, num_layers, num_heads, d_ff, max_len, dropout)

        # Final linear layer maps decoder output to vocabulary logits
        self.out = nn.Linear(d_model, tgt_vocab)

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        # Encode the source sequence
        enc_output = self.encoder(src, src_mask)

        # Decode using the target sequence so far and encoder output
        dec_output = self.decoder(tgt, enc_output, tgt_mask, src_mask)

        # Predict next token probabilities
        output = self.out(dec_output)

        return output
