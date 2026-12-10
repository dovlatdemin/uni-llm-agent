import math
import re
import unicodedata
from collections import Counter


def terms(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.findall(r"[^\W_]+(?:[.,][0-9]+)*", text)


class BM25:
    def __init__(self, blocks):
        self.blocks = blocks
        self.counts = [Counter(terms(block["text"])) for block in blocks]
        self.lengths = [sum(count.values()) for count in self.counts]
        self.average = max(1, sum(self.lengths) / len(blocks))
        self.frequency = Counter(term for count in self.counts for term in count)

    def retrieve(self, query, top_k, max_chars):
        weights = {
            term: math.log1p((len(self.blocks) - df + 0.5) / (df + 0.5))
            for term in dict.fromkeys(terms(query))
            if (df := self.frequency[term])
        }
        scores = []
        for block, count, length in zip(self.blocks, self.counts, self.lengths):
            norm = 1.5 * (0.25 + 0.75 * length / self.average)
            score = sum(weight * 2.5 * count[term] / (count[term] + norm)
                        for term, weight in weights.items() if term in count)
            if score:
                scores.append((block, score))
        scores.sort(key=lambda result: (-result[1], result[0]["bid"]))
        selected = []
        remaining = max_chars
        for block, score in scores:
            size = len(block["text"]) + 160
            if size > remaining:
                continue
            selected.append((block, score))
            remaining -= size
            if len(selected) == top_k:
                break
        return selected
