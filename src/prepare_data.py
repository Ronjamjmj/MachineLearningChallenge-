import argparse, random
from datasets import load_dataset
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=str, default='data')
    ap.add_argument('--test-size', type=float, default=0.2)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ds = load_dataset('stanfordnlp/imdb')
    df_train = pd.DataFrame(ds['train']); df_test = pd.DataFrame(ds['test'])
    train_df, val_df = train_test_split(df_train, test_size=args.test_size, random_state=args.seed, stratify=df_train['label'])

    test_unlabeled = df_test[['text']].copy(); test_unlabeled['id'] = range(len(test_unlabeled)); test_unlabeled = test_unlabeled[['id','text']]
    test_labels = df_test[['label']].copy(); test_labels['id'] = test_unlabeled['id']; test_labels = test_labels[['id','label']]

    train_df.to_csv(out/'train.csv', index=False)
    val_df.to_csv(out/'val.csv', index=False)
    test_unlabeled.to_csv(out/'test_unlabeled.csv', index=False)
    test_labels.to_csv(out/'test_labels.csv', index=False)
    print('Data prepared in', out)

if __name__ == '__main__':
    main()