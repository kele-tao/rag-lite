"""Tokenizer, stemmer and analyzer behaviour."""
from __future__ import annotations

from rag_lite.tokenize import DEFAULT_ANALYZER, STOPWORDS, Analyzer, stem


def test_lowercases_and_splits_on_punctuation() -> None:
    assert DEFAULT_ANALYZER.tokens("Refund POLICY, please!") == ["refund", "policy", "please"]


def test_stopwords_are_removed() -> None:
    tokens = DEFAULT_ANALYZER.tokens("the refund of the invoice")
    assert tokens == ["refund", "invoice"]
    assert "the" in STOPWORDS


def test_numbers_and_identifiers_survive() -> None:
    tokens = DEFAULT_ANALYZER.tokens("error 402 on api-key v2.0 gpt-4")
    assert "402" in tokens
    assert "api-key" in tokens
    assert "gpt-4" in tokens


def test_stemmer_handles_plural_and_ing() -> None:
    assert stem("refunds") == "refund"
    assert stem("billing") == "bill"
    assert stem("restored") == "restor"


def test_stemmer_leaves_short_words_alone() -> None:
    assert stem("cat") == "cat"
    assert stem("402") == "402"


def test_cjk_text_becomes_unigrams_and_bigrams() -> None:
    tokens = DEFAULT_ANALYZER.tokens("退款政策")
    assert "退" in tokens
    assert "退款" in tokens
    assert len(tokens) == 7


def test_emoji_are_ignored_without_crashing() -> None:
    # 'now' is a stopword, so only the real word survives.
    assert DEFAULT_ANALYZER.tokens("refund \U0001f600 now") == ["refund"]


def test_unique_preserves_first_seen_order() -> None:
    assert DEFAULT_ANALYZER.unique("refund invoice refund window") == [
        "refund",
        "invoice",
        "window",
    ]


def test_bag_counts_repeats() -> None:
    bag = DEFAULT_ANALYZER.bag("refund refund window")
    assert bag["refund"] == 2
    assert bag["window"] == 1


def test_min_len_filters_single_characters() -> None:
    analyzer = Analyzer(stem=False, min_len=3)
    assert analyzer.tokens("a an api key") == ["api", "key"]


def test_stemming_can_be_disabled() -> None:
    analyzer = Analyzer(stem=False)
    assert analyzer.tokens("refunds billing") == ["refunds", "billing"]


def test_empty_text_gives_no_tokens() -> None:
    assert DEFAULT_ANALYZER.tokens("") == []
    assert DEFAULT_ANALYZER.tokens("   ...   ") == []


def test_stopword_removal_survives_stemming() -> None:
    # 'it' and 'was' are stopwords; 'refundable' has no suffix this stemmer strips.
    assert DEFAULT_ANALYZER.tokens("it was refundable") == ["refundable"]
