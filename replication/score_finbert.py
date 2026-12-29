"""Score every article with FinBERT. Needs: pip install torch transformers pandas (downloads ProsusAI/finbert).

usage: python score_finbert.py REPO_DIR finbert_scores.csv
"""
import sys, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
n = pd.read_csv(sys.argv[1] + '/data/news/cryptonews.csv')
n = n[pd.to_datetime(n.date, format='%d-%m-%Y %H:%M') < '2022-08-24']       # only articles inside the price period
tok = AutoTokenizer.from_pretrained('ProsusAI/finbert'); m = AutoModelForSequenceClassification.from_pretrained('ProsusAI/finbert').eval()
dev = 'cuda' if torch.cuda.is_available() else 'cpu'; m.to(dev)
lab = {v.lower(): k for k, v in m.config.id2label.items()}; txt = (n.title + '. ' + n.text).tolist(); out = []
with torch.no_grad():
    for i in range(0, len(txt), 32):
        b = tok(txt[i:i + 32], truncation=True, max_length=256, padding=True, return_tensors='pt').to(dev)
        out.append(m(**b).logits.softmax(-1).cpu())
        if i % 1600 == 0: print(i, 'of', len(txt), flush=True)
p = torch.cat(out).numpy()
pd.DataFrame(dict(url=n.url.values, pos=p[:, lab['positive']], neu=p[:, lab['neutral']], neg=p[:, lab['negative']])).to_csv(sys.argv[2], index=False)
