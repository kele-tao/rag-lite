"""Unicode-aware token analysis: tokenizer, light stemmer, stopword filter.

Everything here is deterministic and dependency free. The analyzer is shared by
every retriever so scores are comparable across indexes.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

# ASCII words, dotted/versioned identifiers (3.5, v2.0, gpt-4, api-key) and CJK runs.
_TOKEN_RE = re.compile(
    r"[A-Za-z0-9]+(?:[.+#_-][A-Za-z0-9]+)*"
    r"|[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]+"
)

_CJK_START = 0x3040

STOPWORDS = frozenset(
    ["a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but", "by", "can", "could", "did", "do", "does", "doing", "down", "during", "each", "few", "for", "from", "further", "had", "has", "have", "having", "he", "her", "here", "hers", "him", "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me", "more", "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own", "same", "she", "should", "so", "some", "such", "than", "that", "the", "their", "theirs", "them", "themselves", "then", "there", "these", "they", "this", "those", "through", "to", "too", "under", "until", "up", "very", "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom", "why", "will", "with", "would", "you", "your", "yours", "yourself", "yourselves"]
)

_VOWELS = frozenset("aeiouy")


def _has_vowel(text: str) -> bool:
    return any(char in _VOWELS for char in text)


@lru_cache(maxsize=65536)
def stem(word: str) -> str:
    """Conservative English suffix stemmer (plurals, -ing, -ed).

    Memoised: real corpora repeat a small vocabulary many times, so the cache
    turns per-token stemming into a dictionary lookup after the first sighting.

    Deliberately shallow: it never touches the first three characters and skips
    numeric tokens, so identifiers such as gpt-4 or 402 survive intact.
    """
    if len(word) <= 3 or word.isdigit():
        return word
    if word.endswith("ies") and len(word) > 4:
        word = word[:-3] + "y"
    elif word.endswith("sses"):
        word = word[:-2]
    elif word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    if word.endswith("ing") and len(word) > 5 and _has_vowel(word[:-3]):
        word = word[:-3]
    elif word.endswith("ed") and len(word) > 4 and _has_vowel(word[:-2]):
        word = word[:-2]
    if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "lsz":
        word = word[:-1]
    return word


@dataclass(frozen=True)
class Analyzer:
    """Configurable text -> token pipeline.

    CJK text is indexed as character unigrams plus bigrams, which gives useful
    partial matching without shipping a dictionary segmenter.
    """

    stopwords: frozenset[str] = STOPWORDS
    stem: bool = True
    min_len: int = 2

    def tokens(self, text: str) -> list[str]:
        out: list[str] = []
        append = out.append
        stop = self.stopwords
        do_stem = self.stem
        min_len = self.min_len
        for raw in _TOKEN_RE.findall(text):
            if ord(raw[0]) >= _CJK_START:
                chars = list(raw)
                out.extend(chars)
                out.extend(chars[i] + chars[i + 1] for i in range(len(chars) - 1))
                continue
            if do_stem:
                token = stem(raw.lower())
                if not token or token in stop:
                    continue
                if len(token) >= min_len:
                    append(token)
                continue
            token = raw.lower()
            if token in stop:
                continue
            if len(token) >= min_len:
                append(token)
        return out

    def unique(self, text: str) -> list[str]:
        """Distinct tokens in first-seen order (stable for query expansion)."""
        return list(dict.fromkeys(self.tokens(text)))

    def bag(self, text: str) -> Counter[str]:
        return Counter(self.tokens(text))


DEFAULT_ANALYZER = Analyzer()
