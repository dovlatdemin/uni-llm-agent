import json
from functools import lru_cache

from src.validation import ROOT, index_rows, validate


@lru_cache
def load_paper(article_path):
    path = ROOT / article_path
    paper = json.loads(path.read_text(encoding="utf-8"))
    validate("paper", paper)
    index_rows(paper["blocks"], "bid")
    return paper


def paper_for(row):
    validate("input", row)
    paper = load_paper(row["article_path"])
    if paper["paper_id"] != row["paper_id"]:
        raise ValueError(f"{row['instance_id']}: paper_id differs from article_path")
    return paper
