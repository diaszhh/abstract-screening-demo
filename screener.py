"""The model of the demo: the score of a title with its abstract, and the reading list made from a CSV file."""
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModel, AutoTokenizer

torch.set_num_threads(2)        # the free server gives two processor cores
HERE = Path(__file__).parent
MAX_CHARS = 2200                # the abstracts of the training records were cut in the same way
MAX_ROWS = 300                  # the free server is slow

# scores of the 1,194 training records in the cross-validation; relevant = the record went on to the full-text check
PAST = pd.read_csv(HERE / "scores.csv").sort_values("score", ascending=False)
FOUND = np.sort(PAST.score[PAST.relevant == 1])
CUT = FOUND[int(0.05 * len(FOUND))]                                 # 95% of the relevant records have this score or a higher one
READ = (PAST.score >= CUT).mean()                                   # share of the list above the cut-off


class Screener(nn.Module):                                          # the same network as in the notebook
    def __init__(self):
        super().__init__()
        self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(HERE / "model"))
        self.head = nn.Linear(self.encoder.config.hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        return self.head((h * mask).sum(1) / mask.sum(1)).squeeze(-1)


tokenizer = AutoTokenizer.from_pretrained(HERE / "model")
model = Screener().eval()
missing = set(model.state_dict())
for file in sorted((HERE / "model").glob("*.safetensors")):         # several files, because GitHub does not take files over 100 MB
    part = {k: v.float() for k, v in load_file(file).items()}
    model.load_state_dict(part, strict=False)                       # one file at a time: the free server has little memory
    missing -= set(part)
assert not missing, f"weights are missing: {missing}"


@torch.no_grad()
def scores(titles, abstracts, progress=lambda share: None):
    texts = [re.sub(r"\s+", " ", f"{t}. {a[:MAX_CHARS]}").strip() for t, a in zip(titles, abstracts)]
    p, order = np.zeros(len(texts)), np.argsort([len(t) for t in texts])        # texts of similar length together: less padding
    for i in range(0, len(order), 8):
        progress(i / len(order))                                    # moves the bar on the page; here the page can also stop an old calculation
        k = order[i:i + 8]
        batch = tokenizer([texts[j] for j in k], padding=True, truncation=True, max_length=512, return_tensors="pt")
        p[k] = torch.sigmoid(model(batch["input_ids"], batch["attention_mask"])).numpy()
    return p


def warning(abstract):
    """Why the score of a record cannot be trusted, or an empty text. A person reads every record with a warning."""
    words = abstract.lower().split()
    if not words:
        return "There is no abstract. In the training 80% of such records went on to the full-text check, so almost any title gets a high score."
    if len(words) < 50:
        return "The abstract is very short. The model was trained on full English abstracts, so the score is not reliable."
    if sum(w in ("the", "of", "and") for w in words) < 3:           # every full abstract of the training has at least 4 of these words
        return "The text does not look like English. The model knows only English, so the score means nothing."
    return ""


def one_record(title, abstract):
    title = title.strip()
    if not title:
        raise ValueError("Please enter a title.")
    p, why = scores([title], [abstract])[0], warning(abstract)
    closest = (PAST.score - p).abs().nsmallest(100).index           # the 100 training records with the closest scores
    return dict(title=title, score=p, read=p >= CUT or why != "", warning=why,
                place=(PAST.score > p).mean(), similar=int(PAST.relevant[closest].sum()))          # place: 0% = top of the reading list


def read_file(data):
    """CSV file as bytes -> table with the columns title and abstract; ValueError with a clear message if this is not possible."""
    try:
        text = data.decode("utf-8-sig")
        sep = max(",;\t", key=text.split("\n", 1)[0].count)         # Excel often saves CSV files with a semicolon
        d = pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=False).fillna("")
        if not isinstance(d.index, pd.RangeIndex):                  # a row with more cells than the header: pandas would shift the columns
            raise ValueError
    except (ValueError, pd.errors.ParserError):                     # wrong encoding, empty or broken file
        raise ValueError("This file cannot be read. Please save it as CSV in UTF-8 with the columns title and abstract. A text with commas must stand in quotes.") from None
    d.columns = d.columns.str.strip().str.lower()
    d = d.loc[:, ~d.columns.duplicated()].drop(columns=["place", "score", "decision", "warning"], errors="ignore")       # a downloaded list can be uploaded again
    if not {"title", "abstract"} <= set(d):
        raise ValueError("The file needs two columns with the names title and abstract.")
    d = d[d.title.str.strip() != ""].copy()
    if not 0 < len(d) <= MAX_ROWS:
        raise ValueError(f"The file has {len(d)} records with a title. This demo takes from 1 to {MAX_ROWS}.")
    return d


def reading_list(data, progress=lambda share: None):
    d = read_file(data)
    d["score"] = scores(d.title, d.abstract, progress)
    d["warning"] = d.abstract.map(warning)
    d["decision"] = np.where((d.score >= CUT) | (d.warning != ""), "read", "skip")
    d = d.sort_values(["decision", "score"], ascending=[True, False])           # "read" stands before "skip"
    d.insert(0, "place", range(1, len(d) + 1))
    return d
