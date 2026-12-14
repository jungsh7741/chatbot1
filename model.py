import re
import torch
from torch import nn

PAD, UNK, BOS, EOS = range(4)

def tokenize(text):
    return re.findall(r'[가-힣]+|[a-z]+|\d+|[^\w\s]', text.lower())

class Seq2Seq(nn.Module):
    def __init__(self, source_size, target_size, cell='lstm', hidden=96):
        super().__init__()
        recurrent = {'rnn': nn.RNN, 'lstm': nn.LSTM}[cell]
        self.src = nn.Embedding(source_size, hidden, padding_idx=PAD)
        self.dst = nn.Embedding(target_size, hidden, padding_idx=PAD)
        self.enc = recurrent(hidden, hidden, batch_first=True)
        self.dec = recurrent(hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, target_size)

    def encode(self, x):
        packed = nn.utils.rnn.pack_padded_sequence(self.src(x), x.ne(PAD).sum(1).cpu(), batch_first=True, enforce_sorted=False)
        return self.enc(packed)[1]

    def forward(self, x, y):
        return self.out(self.dec(self.dst(y), self.encode(x))[0])

    @torch.inference_mode()
    def generate(self, x, limit=40):
        state = self.encode(x)
        token = x.new_full((1, 1), BOS)
        ids = []
        for _ in range(limit):
            h, state = self.dec(self.dst(token), state)
            token = self.out(h).argmax(-1)
            idx = token.item()
            if idx == EOS:
                return ids
            ids.append(idx)
        return None
