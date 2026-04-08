from __future__ import annotations

import re
import string
from dataclasses import dataclass
from typing import Iterable, List, Optional

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from sklearn.base import BaseEstimator, TransformerMixin


_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_WS_RE = re.compile(r"\s+")
_NON_ALPHA_NUM_RE = re.compile(r"[^a-z0-9\s]+")


def ensure_nltk_data() -> None:
    """
    Ensures required NLTK resources exist. Safe to call multiple times.
    """
    required = [
        ("tokenizers/punkt", "punkt"),
        # Newer NLTK versions may require this for sentence tokenization internals.
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]
    for path, name in required:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


@dataclass(frozen=True)
class CleanTextConfig:
    language: str = "english"
    min_token_len: int = 2
    keep_numbers: bool = True


class EmailTextCleaner:
    """
    ML-first text cleaning for email subject+body.
   
    """

    def __init__(self, config: Optional[CleanTextConfig] = None):
        ensure_nltk_data()
        self.config = config or CleanTextConfig()
        self._stop = set(stopwords.words(self.config.language))
        self._lemmatizer = WordNetLemmatizer()

    def clean(self, text: str) -> str:
        if text is None:
            return ""

        t = text.lower()
        t = t.translate(_PUNCT_TABLE)
        t = _NON_ALPHA_NUM_RE.sub(" ", t)
        t = _WS_RE.sub(" ", t).strip()

        tokens = word_tokenize(t)
        out: List[str] = []
        for tok in tokens:
            if tok in self._stop:
                continue
            if len(tok) < self.config.min_token_len:
                continue
            if not self.config.keep_numbers and tok.isdigit():
                continue
            out.append(self._lemmatizer.lemmatize(tok))
        return " ".join(out)

    def clean_many(self, texts: Iterable[str]) -> List[str]:
        return [self.clean(t) for t in texts]


class SklearnTextCleaner(BaseEstimator, TransformerMixin):
    """
    scikit-learn compatible transformer that cleans raw text.

    It is designed to be joblib-picklable (no local closures).
    """

    def __init__(self, language: str = "english", min_token_len: int = 2, keep_numbers: bool = True):
        self.language = language
        self.min_token_len = min_token_len
        self.keep_numbers = keep_numbers
        self._cleaner: Optional[EmailTextCleaner] = None

    def _get_cleaner(self) -> EmailTextCleaner:
        if self._cleaner is None:
            cfg = CleanTextConfig(language=self.language, min_token_len=self.min_token_len, keep_numbers=self.keep_numbers)
            self._cleaner = EmailTextCleaner(cfg)
        return self._cleaner

    def fit(self, X, y=None):
        self._get_cleaner()
        return self

    def transform(self, X):
        cleaner = self._get_cleaner()
        return cleaner.clean_many(X)

    def __getstate__(self):
        state = self.__dict__.copy()
        # Recreate heavy NLTK objects on load to avoid pickle issues across machines.
        state["_cleaner"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)


def join_subject_body(subject: str, body: str) -> str:
    subject = subject or ""
    body = body or ""
    combined = f"{subject}\n\n{body}".strip()
    return combined

