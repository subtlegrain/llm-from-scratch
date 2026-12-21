from pathlib import Path

import pytest

from llm_from_scratch.tokenizer import Tokenizer

TEXT = "low lower lowest low low newer newest wider widest " * 20


@pytest.mark.parametrize(
    "text", ["", "hello  world\n\n", "नेपाल राम्रो छ।", "🙂 x=1;\t", "low lowest"]
)
def test_round_trip_never_loses_text(text: str) -> None:
    tok = Tokenizer.train(TEXT, 300)
    assert tok.decode(tok.encode(text)) == text


def test_training_shortens_text_it_has_seen() -> None:
    assert len(Tokenizer.train(TEXT, 300).encode(TEXT)) < len(Tokenizer().encode(TEXT)) / 2


def test_first_merge_is_the_most_common_pair() -> None:
    assert Tokenizer.train("abababab", 257).merges == [(ord("a"), ord("b"))]


def test_training_stops_when_nothing_is_left_to_merge() -> None:
    assert len(Tokenizer.train("ab", 1000).merges) == 1


def test_half_a_character_does_not_crash() -> None:
    assert Tokenizer().decode([0xE0]) == "\ufffd"


def test_save_and_load(tmp_path: Path) -> None:
    tok = Tokenizer.train(TEXT, 300)
    tok.save(tmp_path / "tok.json")
    assert Tokenizer.load(tmp_path / "tok.json").encode(TEXT) == tok.encode(TEXT)


def test_vocab_must_hold_every_byte() -> None:
    with pytest.raises(ValueError, match="256"):
        Tokenizer.train(TEXT, 100)
