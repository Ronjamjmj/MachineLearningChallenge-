import argparse, time, csv
from pathlib import Path
import pandas as pd
import re
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from torch.optim.lr_scheduler import OneCycleLR, CosineAnnealingLR
from collections import Counter

_token_re = re.compile(r"[^a-z0-9']+")

def basic_english_tokenize(text: str):
    text = text.lower()
    return [t for t in _token_re.split(text) if t]

class TextDS(Dataset):
    def __init__(self, df, vocab, tokenizer, max_len=256):
        self.texts = df['text'].tolist()
        self.labels = df['label'].tolist() if 'label' in df.columns else None
        self.vocab = vocab; self.tok = tokenizer; self.max_len = max_len
    def __len__(self): return len(self.texts)
    def encode(self, text):
        ids = [self.vocab.get(tok, self.vocab['<unk>']) for tok in self.tok(text)][:self.max_len]
        return torch.tensor(ids, dtype=torch.long)
    def __getitem__(self, i):
        x = self.encode(self.texts[i])
        y = -1 if self.labels is None else int(self.labels[i])
        return x, y

def collate_pad(batch):
    xs, ys = zip(*batch)
    lens = torch.tensor([len(x) for x in xs], dtype=torch.long)
    xs = pad_sequence(xs, batch_first=True, padding_value=0)
    ys = torch.tensor(ys, dtype=torch.long)
    return xs, ys, lens

def build_vocab(texts, tokenizer, vocab_size=30000, min_freq=2):
    counter = Counter()
    for t in texts: counter.update(tokenizer(t))
    itos = ['<pad>','<unk>']
    for tok, freq in counter.most_common():
        if freq < min_freq: break
        if tok in itos: continue
        itos.append(tok)
        if len(itos) >= vocab_size: break
    return {tok:i for i,tok in enumerate(itos)}

def get_act(name):
    name = name.lower()
    return {'relu': nn.ReLU, 'leakyrelu': lambda: nn.LeakyReLU(0.1), 'gelu': nn.GELU, 'silu': nn.SiLU, 'tanh': nn.Tanh}.get(name, nn.ReLU)

class MLP(nn.Module):
    def __init__(self, vocab_size, emb_dim, hidden_dim, num_classes=2, act='relu', dropout=0.2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        A = get_act(act)
        self.net = nn.Sequential(nn.Linear(emb_dim, hidden_dim), A(), nn.Dropout(dropout), nn.Linear(hidden_dim, num_classes))
    def forward(self, x, lengths):
        mask = (x != 0).float().unsqueeze(-1)
        em = self.emb(x); s = (em * mask).sum(dim=1); d = mask.sum(dim=1).clamp_min(1.0)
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

def evaluate(model, loader, device, criterion):
    model.eval()
    total_loss, total_acc, total_n = 0.0, 0.0, 0
    with torch.no_grad():
        for x, y, lengths in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x, lengths)
            loss = criterion(logits, y)
            total_loss += loss.item() * y.size(0)
            total_acc  += (logits.argmax(1) == y).float().sum().item()
            total_n    += y.size(0)
    return total_loss/total_n, total_acc/total_n

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', type=str, default='data')
    ap.add_argument('--out-dir', type=str, default='models/run1')
    ap.add_argument('--arch', type=str, default='lstm', choices=['mlp','lstm','cnn'])
    ap.add_argument('--act', type=str, default='relu', choices=['relu','leakyrelu','gelu','silu','tanh'])
    ap.add_argument('--emb-dim', type=int, default=100)
    ap.add_argument('--hidden-dim', type=int, default=128)
    ap.add_argument('--layers', type=int, default=1)
    ap.add_argument('--bidir', action='store_true')
    ap.add_argument('--channels', type=int, default=100)
    ap.add_argument('--dropout', type=float, default=0.2)
    ap.add_argument('--vocab-size', type=int, default=30000)
    ap.add_argument('--min-freq', type=int, default=2)
    ap.add_argument('--max-len', type=int, default=256)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--optimizer', type=str, default='adamw', choices=['adam','adamw','sgd'])
    ap.add_argument('--momentum', type=float, default=0.9)
    ap.add_argument('--scheduler', type=str, default='onecycle', choices=['none','onecycle','cosine'])
    ap.add_argument('--grad-clip', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--amp', action='store_true')
    args = ap.parse_args()

    torch.manual_seed(args.seed)

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(Path(args.data_dir)/'train.csv')
    val_df   = pd.read_csv(Path(args.data_dir)/'val.csv')

    tok = basic_english_tokenize
    vocab = build_vocab(train_df['text'].tolist(), tok, vocab_size=args.vocab_size, min_freq=args.min_freq)
    print(f"[INFO] Vocab size: {len(vocab)}")

    ds_tr = TextDS(train_df, vocab, tok, max_len=args.max_len)
    ds_va = TextDS(val_df, vocab, tok, max_len=args.max_len)
    dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, collate_fn=collate_pad)
    dl_va = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False, collate_fn=collate_pad)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if args.arch == 'mlp':
        model = MLP(len(vocab), args.emb_dim, args.hidden_dim, act=args.act, dropout=args.dropout)
    elif args.arch == 'cnn':
        model = TextCNN(len(vocab), args.emb_dim, act=args.act, dropout=args.dropout, channels=args.channels)
    else:
        model = LSTM(len(vocab), args.emb_dim, args.hidden_dim, num_layers=args.layers, bidir=args.bidir, act=args.act, dropout=args.dropout)
    model.to(device)
    print(f"[INFO] Arch: {args.arch} | Act: {args.act} | Params: {sum(p.numel() for p in model.parameters())}")

    if args.optimizer == 'adamw':
        opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    elif args.optimizer == 'adam':
        opt = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    else:
        opt = optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.wd)

    if args.scheduler == 'onecycle':
        sched = OneCycleLR(opt, max_lr=args.lr, steps_per_epoch=len(dl_tr), epochs=args.epochs)
    elif args.scheduler == 'cosine':
        sched = CosineAnnealingLR(opt, T_max=args.epochs)
    else:
        sched = None

    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    crit = nn.CrossEntropyLoss()

    log = out/'log.csv'
    with open(log, 'w', newline='') as f:
        csv.writer(f).writerow(['epoch','train_loss','train_acc','val_loss','val_acc','lr'])

    best_acc, best_path = 0.0, out/'best.pt'
    for epoch in range(1, args.epochs+1):
        model.train()
        t0 = time.perf_counter()
        total_loss=total_acc=total_n=0
        for x, y, lengths in dl_tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=args.amp):
                logits = model(x, lengths); loss = crit(logits, y)
            scaler.scale(loss).backward()
            if args.grad_clip:
                scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(opt); scaler.update()
            if sched and isinstance(sched, OneCycleLR): sched.step()
            total_loss += loss.item()*y.size(0)
            total_acc += (logits.argmax(1)==y).float().sum().item()
            total_n += y.size(0)
        if sched and not isinstance(sched, OneCycleLR): sched.step()

        tr_loss, tr_acc = total_loss/total_n, total_acc/total_n
        va_loss, va_acc = evaluate(model, dl_va, device, crit)
        dt = time.perf_counter()-t0
        lr_cur = opt.param_groups[0]['lr']
        print(f"Epoch {epoch}/{args.epochs} | {dt:.1f}s | lr={lr_cur:.2e} | train {tr_loss:.4f}/{tr_acc:.4f} | val {va_loss:.4f}/{va_acc:.4f}")
        with open(log, 'a', newline='') as f:
            csv.writer(f).writerow([epoch, tr_loss, tr_acc, va_loss, va_acc, lr_cur])
        if va_acc > best_acc:
            best_acc = va_acc
            torch.save({'model_state': model.state_dict(), 'args': vars(args), 'vocab': vocab}, best_path)

    print(f"[INFO] Best val_acc: {best_acc:.4f} | ckpt: {best_path}")

if __name__ == '__main__':
    main()