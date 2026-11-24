# 🏆 Student Challenge: IMDB Sentiment – Neural Text Classifier

Baue einen Textklassifikator für IMDB-Filmrezensionen (positiv/negativ). Trainiere auf Train/Val und sage für ein verstecktes Testset voraus.
Bewertung: **F1-Score (macro)** auf Hidden-Test.

## Quickstart
conda activate ml
pip install datasets torchtext
python src/prepare_data.py --out data --test-size 0.2 --seed 42
python src/train_text.py --data-dir data --out-dir models/run1 --arch lstm --act gelu --emb-dim 100 --hidden-dim 128 --dropout 0.3 --lr 2e-3 --wd 1e-4 --batch-size 128 --epochs 5 --scheduler onecycle --max-len 256 --vocab-size 30000 --optimizer adamw --amp
python src/predict.py --data-dir data --ckpt models/run1/best.pt --out outputs/predictions_run1.csv