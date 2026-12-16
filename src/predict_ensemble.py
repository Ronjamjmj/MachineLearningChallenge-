import argparse
import re
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

_token_re = re.compile(r"[^a-z0-9']+")


def basic_english_tokenize(text: str):
    text = text.lower()
    return [token for token in _token_re.split(text) if token]


class TextDS(Dataset):
    def __init__(self, df, vocab, max_len):
        self.texts = df["text"].tolist()
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        tokens = basic_english_tokenize(self.texts[index])
        ids = [self.vocab.get(token, self.vocab["<unk>"]) for token in tokens][:self.max_len]
        return torch.tensor(ids, dtype=torch.long)


def collate_pad(batch):
    lengths = torch.tensor([len(sequence) for sequence in batch], dtype=torch.long)
    sequences = pad_sequence(batch, batch_first=True, padding_value=0)
    return sequences, lengths


def get_act(name):
    return {
        "relu": nn.ReLU,
        "leakyrelu": lambda: nn.LeakyReLU(0.1),
        "gelu": nn.GELU,
        "silu": nn.SiLU,
        "tanh": nn.Tanh,
    }.get(name.lower(), nn.ReLU)


class LSTM(nn.Module):
    def __init__(self, vocab_size, emb_dim, hidden_dim, num_layers=1,
                 bidir=False, num_classes=2, dropout=0.2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.rnn = nn.LSTM(
            emb_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidir,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        output_dim = hidden_dim * (2 if bidir else 1)
        self.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(output_dim, num_classes))

    def forward(self, x, lengths):
        em = self.emb(x)
        _, (hidden, _) = self.rnn(em)
        if self.rnn.bidirectional:
            h = torch.cat([hidden[-2], hidden[-1]], dim=-1)
        else:
            h = hidden[-1]
        return self.fc(h)


class TextCNN(nn.Module):
    def __init__(self, vocab_size, emb_dim, num_classes=2, dropout=0.2,
                 channels=100, kernel_sizes=(3, 4, 5)):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv1d(emb_dim, channels, kernel_size)
            for kernel_size in kernel_sizes
        ])
        self.proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(len(kernel_sizes) * channels, num_classes),
        )

    def forward(self, x, lengths):
        em = self.emb(x).transpose(1, 2)
        features = [torch.max(torch.relu(conv(em)), dim=-1)[0] for conv in self.convs]
        h = torch.cat(features, dim=-1)
        return self.proj(h)


def load_model(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["args"]
    vocab = checkpoint["vocab"]

    if config["arch"] == "cnn":
        model = TextCNN(
            len(vocab),
            config["emb_dim"],
            dropout=config["dropout"],
            channels=config["channels"],
        )
    elif config["arch"] == "lstm":
        model = LSTM(
            len(vocab),
            config["emb_dim"],
            config["hidden_dim"],
            num_layers=config["layers"],
            bidir=config["bidir"],
            dropout=config["dropout"],
        )
    else:
        raise ValueError("Das Ensemble unterstützt nur cnn und lstm.")

    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, vocab, config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--ckpts", nargs="+", required=True)
    parser.add_argument("--out", default="outputs/RonjaNehmeier.csv")
    parser.add_argument("--max-lens", nargs="+", type=int, default=None)
    parser.add_argument("--weights", nargs="+", type=float, default=None)
    args = parser.parse_args()

    if args.max_lens is None:
        max_lens = [256] * len(args.ckpts)
    else:
        if len(args.max_lens) != len(args.ckpts):
            raise ValueError("Für jedes Checkpoint muss genau eine max_len angegeben werden.")
        max_lens = args.max_lens

    if args.weights is None:
        weights = [1.0] * len(args.ckpts)
    else:
        if len(args.weights) != len(args.ckpts):
            raise ValueError("Für jedes Checkpoint muss genau ein Gewicht angegeben werden.")
        weights = args.weights

    if sum(weights) <= 0:
        raise ValueError("Die Summe der Ensemble-Gewichte muss positiv sein.")

    data_frame = pd.read_csv(Path(args.data_dir) / "test_unlabeled.csv")
    models = []

    for checkpoint_path in args.ckpts:
        model, vocab, _ = load_model(checkpoint_path)
        models.append((model, vocab))

    model_predictions = []
    with torch.no_grad():
        for (model, vocab), max_len in zip(models, max_lens):
            dataset = TextDS(data_frame, vocab, max_len)
            loader = DataLoader(dataset, batch_size=256, shuffle=False, collate_fn=collate_pad)
            probabilities = []
            for sequences, lengths in loader:
                logits = model(sequences, lengths)
                probabilities.append(torch.softmax(logits, dim=1))
            model_predictions.append(torch.cat(probabilities, dim=0))

    ensemble_weights = torch.tensor(weights, dtype=torch.float32).view(-1, 1, 1)
    ensemble_probabilities = (
        torch.stack(model_predictions, dim=0) * ensemble_weights
    ).sum(dim=0) / sum(weights)
    predictions = ensemble_probabilities.argmax(dim=1).tolist()
    output = pd.DataFrame({"id": data_frame["id"], "label": predictions})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.out, index=False)
    print(f"Wrote ensemble predictions to {args.out}")


if __name__ == "__main__":
    main()
