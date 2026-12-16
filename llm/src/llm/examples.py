"""Few-shot examples for the LLM tier, retrieved from the training split.

For each comment to judge, the k most similar labelled training comments (TF-IDF over words and character n-grams)
are shown to the LLM first, so it sees how these annotators labelled comments like this one. `balanced` takes half
from each class, so the LLM sees the closest toxic and the closest non-toxic examples even though under 2% of
comments are toxic. Only training comments are ever shown, so validation and test stay unseen.
"""

from __future__ import annotations

import numpy as np

from modcascade.common import schema


class Retriever:
    def __init__(self, dataset: str = "ccc", pool_split: str = "train"):
        from scipy.sparse import hstack
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.pool = list(schema.iter_examples(dataset, pool_split))
        texts = [e["text"] for e in self.pool]
        self.words = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(texts)
        self.chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True).fit(texts)
        self._hstack = hstack
        self.matrix = self._embed(texts)
        self.labels = np.array([int(e["label"]) for e in self.pool])
        self.parents = [e.get("parent_text") for e in self.pool]
        self.ids = [e["id"] for e in self.pool]

    def _embed(self, texts):
        from sklearn.preprocessing import normalize

        return normalize(self._hstack([self.words.transform(texts), self.chars.transform(texts)]).tocsr())

    def nearest(self, example: dict, k: int, balanced: bool = False) -> tuple[dict, ...]:
        """The k most similar training comments, least similar first (the closest sits next to the target). Leaves
        out the comment itself and its siblings (same parent), so tuning on the training split stays honest."""
        sims = (self.matrix @ self._embed([example["text"]]).T).toarray().ravel()
        parent = example.get("parent_text")
        for i, (pid, p) in enumerate(zip(self.ids, self.parents, strict=True)):
            if pid == example["id"] or (parent is not None and p == parent):
                sims[i] = -np.inf
        order = np.argsort(-sims)
        if balanced:
            pos = [i for i in order if self.labels[i] == 1][: k // 2]
            neg = [i for i in order if self.labels[i] == 0][: k - len(pos)]
            chosen = sorted(pos + neg, key=lambda i: sims[i])
        else:
            chosen = list(order[:k][::-1])
        return tuple(
            {"id": self.ids[i], "text": self.pool[i]["text"], "parent_text": self.parents[i], "label": int(self.labels[i]),
             "share": self.pool[i].get("tox_frac_with_context")}
            for i in chosen
        )
