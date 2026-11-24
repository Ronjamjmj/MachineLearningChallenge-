import argparse, pandas as pd, torch
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import re
import torch.nn as nn

_token_re = re.compile(r"[^a-z0-9']+")

def basic_english_tokenize(text: str):
    text = text.lower()
    return [t for t in _token_re.split(text) if t]

def get_act(name):
    name = name.lower()
    return {'relu': nn.ReLU, 'leakyrelu': lambda: nn.LeakyReLU(0.1), 'gelu': nn.GELU, 'silu': nn.SiLU, 'tanh': nn.Tanh}.get(name, nn.ReLU)

class TextDS(Dataset):
    def __init__(self, df, vocab, tokenizer, max_len=256):
        self.texts = df['text'].tolist(); self.vocab = vocab; self.tok = tokenizer; self.max_len = max_len
    def __len__(self): return len(self.texts)
    def encode(self, text):
        ids = [self.vocab.get(tok, self.vocab['<unk>']) for tok in self.tok(text)][:self.max_len]
        return torch.tensor(ids, dtype=torch.long)
    def __getitem__(self, i): return self.encode(self.texts[i])

def collate_pad(batch):
    lens = torch.tensor([len(x) for x in batch], dtype=torch.long)
    xs = pad_sequence(batch, batch_first=True, padding_value=0)
    return xs, lens

class MLP(nn.Module):
    def __init__(self, vocab_size, emb_dim, hidden_dim, num_classes=2, act='relu', dropout=0.2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        A = get_act(act)
        self.net = nn.Sequential(nn.Linear(emb_dim, hidden_dim), A(), nn.Dropout(dropout), nn.Linear(hidden_dim, num_classes))
    def forward(self, x, lengths):
        mask = (x != 0).float().unsqueeze(-1); em = self.emb(x)
        s = (em * mask).sum(dim=1); d = mask.sum(dim=1).clamp_min(1.0)
        return self.net(s/d)

class LSTM(nn.Module):
    def __init__(self, vocab_size, emb_dim, hidden_dim, num_layers=1, bidir=False, num_classes=2, act='relu', dropout=0.2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.rnn = nn.LSTM(emb_dim, hidden_dim, num_layers=num_layers, batch_first=True, bidirectional=bidir, dropout=dropout if num_layers>1 else 0.0)
        out_dim = hidden_dim * (2 if bidir else 1)
        self.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(out_dim, num_classes))
    def forward(self, x, lengths):
        em = self.emb(x); _, (hn, _) = self.rnn(em)
        h = torch.cat([hn[-2], hn[-1]], dim=-1) if self.rnn.bidirectional else hn[-1]
        return self.fc(h)

class TextCNN(nn.Module):
    def __init__(self, vocab_size, emb_dim, num_classes=2, act='relu', dropout=0.2, channels=100, kernel_sizes=(3,4,5)):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(emb_dim, channels, k) for k in kernel_sizes])
        self.proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(len(kernel_sizes)*channels, num_classes))
    def forward(self, x, lengths):
        em = self.emb(x).transpose(1,2)
        fs = [torch.max(torch.relu(conv(em)), dim=-1)[0] for conv in self.convs]
        h = torch.cat(fs, dim=-1)
        return self.proj(h)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', type=str, default='data')
    ap.add_argument('--ckpt', type=str, required=True)
    ap.add_argument('--out', type=str, default='outputs/predictions.csv')
    ap.add_argument('--max-len', type=int, default=256)
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location='cpu')
    cfg  = ckpt['args']; vocab = ckpt['vocab']
    arch = cfg['arch']; act = cfg['act']

    if arch == 'mlp':
        model = MLP(len(vocab), cfg['emb_dim'], cfg['hidden_dim'], act=act, dropout=cfg['dropout'])
    elif arch == 'cnn':
        model = TextCNN(len(vocab), cfg['emb_dim'], act=act, dropout=cfg['dropout'], channels=cfg['channels'])
    else:
        model = LSTM(len(vocab), cfg['emb_dim'], cfg['hidden_dim'], num_layers=cfg['layers'], bidir=cfg['bidir'], act=act, dropout=cfg['dropout'])
    model.load_state_dict(ckpt['model_state']); model.eval()

    import pandas as pd
    tok = basic_english_tokenize
    df = pd.read_csv(Path(args.data_dir)/'test_unlabeled.csv')
    ds = TextDS(df, vocab, tok, max_len=args.max_len)
    loader = DataLoader(ds, batch_size=256, shuffle=False, collate_fn=collate_pad)

    preds_all = []
    with torch.no_grad():
        for xb, lengths in loader:
            logits = model(xb, lengths)
            preds = logits.argmax(1).tolist()
            preds_all.extend(preds)

    sub = pd.DataFrame({'id': df['id'], 'label': preds_all})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(args.out, index=False)
    print('Wrote predictions to', args.out)

if __name__ == '__main__':
    main()