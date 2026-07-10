import yaml
import torch
from torch.nn.utils.rnn import pad_sequence
from model import Transformer
import torch.nn as nn
import torch.optim as optim
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[0]
RESOURCE = BASE_DIR / "data" / "sample_greetings.yml"
with open(RESOURCE, "r") as f:
    data = yaml.safe_load(f)

pairs = data["conversations"]       # list of [input, output]
print(f"Loaded {len(pairs)} pairs")


# base tokens
word2idx = {"<pad>":0, "<sos>":1, "<eos>":2}
idx2word = {0:"<pad>", 1:"<sos>", 2:"<eos>"}
idx = 3

# collect unique words
for inp, out in pairs:
    for word in (inp + " " + out).split():
        w = word.lower()
        if w not in word2idx:
            word2idx[w] = idx
            idx2word[idx] = w
            idx += 1

PAD_IDX, SOS_IDX, EOS_IDX = 0, 1, 2

def encode(sentence):
    return [SOS_IDX] + [word2idx[w.lower()] for w in sentence.split()] + [EOS_IDX]

src_seqs = [encode(inp) for inp, _ in pairs]
tgt_seqs = [encode(out) for _, out in pairs]

src = pad_sequence([torch.tensor(s) for s in src_seqs],
                   batch_first=True, padding_value=PAD_IDX)
tgt = pad_sequence([torch.tensor(t) for t in tgt_seqs],
                   batch_first=True, padding_value=PAD_IDX)

print("src shape:", src.shape, "tgt shape:", tgt.shape)

model = Transformer(src_vocab=len(word2idx), tgt_vocab=len(word2idx),
                    d_model=64, num_layers=2, num_heads=8, d_ff=128)
criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
optimizer = optim.Adam(model.parameters(), lr=1e-3)

def train(model, src, tgt, epochs=200):
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        tgt_in  = tgt[:, :-1]
        tgt_out = tgt[:, 1:]

        seq_len = tgt_in.size(1)
        tgt_mask = torch.triu(torch.ones((1, seq_len, seq_len)), diagonal=1).bool()

        output = model(src, tgt_in, src_mask=None, tgt_mask=tgt_mask)
        loss = criterion(output.view(-1, output.size(-1)), tgt_out.reshape(-1))

        loss.backward()
        optimizer.step()
        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1:03d} | Loss: {loss.item():.4f}")

train(model, src, tgt)

def greedy_decode(model, src, max_len=64, start_symbol=SOS_IDX):
    model.eval()
    with torch.no_grad():
        enc_out = model.encoder(src, None)
        ys = torch.ones(1,1).fill_(start_symbol).long()
        for i in range(max_len-1):
            tgt_mask = torch.triu(torch.ones((1, ys.size(1), ys.size(1))), diagonal=1).bool()
            out = model.decoder(ys, enc_out, tgt_mask)
            out = model.out(out)
            prob = out[:, -1, :]
            _, next_word = torch.max(prob, dim=1)
            next_token = next_word.item()
            ys = torch.cat([ys, torch.ones(1,1).fill_(next_token).long()], dim=1)
            if next_token == EOS_IDX:
                break
    return ys

def chat(input_sentence):
    tokens = [SOS_IDX] + [word2idx.get(w.lower(), 0) for w in input_sentence.split()] + [EOS_IDX]
    src_test = torch.tensor([tokens])
    out = greedy_decode(model, src_test)
    print("Input :", input_sentence)
    print("Output:", " ".join(idx2word[int(i)] for i in out[0]))

chat("Hello")
chat("tell me a joke")
