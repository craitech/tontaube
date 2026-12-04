"""A short first segment for the streaming model (request field first_segment, STREAM_MODEL_FIRST_SEGMENT*).

The rule (tontaube/text.py first_segment_pieces): the first text piece, when longer than the bound, is cut at its last
sentence end, else its last clause mark (; : ,), that leaves a first piece of SHORT_PIECE_CHARS to the bound and a rest
of at least SHORT_PIECE_CHARS, never on a 1-2-word sentence, never inside a number or after an abbreviation; without
such a mark nothing changes. With a growth factor the rest of that piece is cut so each piece is at most that factor
times the text before it. Later pieces never change and the text is kept as it was. The stream (tontaube/direct/stream.py)
applies it in start mode fast only, gives the first window no lookahead when it ends a sentence and
its own lookahead setting otherwise (0 = none), keeps
segment_controls aligned, and with the default "full" behaves exactly as before. Requests: the field needs the
streaming model, and "short" with start_mode natural is refused.
"""
import os
import re

import pytest
from pydantic import ValidationError

from tontaube.config import TEXT_MARKER, ServerConfig
from tontaube.main import TTSRequest, TTSRequestOptionError, _model_error, _streaming_option_error, _synthesize
from tontaube.text import SHORT_PIECE_CHARS, ends_sentence, first_segment_pieces
from tests.test_direct_stream import STREAM_MODEL_NAME, SimpleNamespace, _collect, _FakeDirect, _tts
from tests.test_inference import make_engine

S1 = "The harbour was quiet that morning, and the boats lay still on the grey water."           # 78
S2 = "Nobody on the quay said a word while the fog came slowly in from the open sea."          # 78
S3 = "Later that day the fishermen gathered at the inn, talking about the long winter ahead."  # 87


def _words(pieces):
    return " ".join(pieces).split()


# ------------------------------------------------------------------------------------------------ the rule
def test_short_pieces_are_left_alone():
    pieces = ["A first piece that is already short enough.", S3]
    assert first_segment_pieces(pieces, 120) == (pieces, [0, 1])
    assert first_segment_pieces([], 120) == ([], [])
    with pytest.raises(ValueError):
        first_segment_pieces(pieces, 0)


def test_cuts_at_the_last_sentence_end_within_the_bound():
    text = " ".join([S1, S2, S3])
    pieces, origins = first_segment_pieces([text, "Next piece stays as it is, whatever its length may be."], 170)
    assert pieces[0] == f"{S1} {S2}"                                # 157: the last sentence end within 170
    assert pieces[1:] == [S3, "Next piece stays as it is, whatever its length may be."] and origins == [0, 0, 1]
    pieces, _ = first_segment_pieces([text], 100)
    assert pieces == [S1, f"{S2} {S3}"]                             # no growth: one cut only
    assert _words(pieces) == text.split()


def test_falls_back_to_a_clause_mark_and_never_cuts_at_a_plain_space():
    text = ("When the fog came in from the open sea, the fishermen pulled their boats onto the shingle; nobody "
            "wanted to be out there at night, not even the old captain who had seen every storm of the last forty "
            "years.")
    pieces, _ = first_segment_pieces([text], 100)
    assert pieces[0] == "When the fog came in from the open sea, the fishermen pulled their boats onto the shingle;"
    pieces, _ = first_segment_pieces([text], 60)                    # "...open sea," is 39 < SHORT_PIECE_CHARS:
    assert pieces[0].endswith("shingle;")                           # the first mark after the bound (up to 2 x 60)
    assert first_segment_pieces([text], 40) == ([text], [0])        # nothing within 80
    plain = "word " * 80
    assert first_segment_pieces([plain.strip()], 100) == ([plain.strip()], [0])   # no mark: no cut


def test_never_inside_a_number_or_after_an_abbreviation_or_on_a_short_sentence():
    number = "In the year of the great flood the town counted 2,000 houses and 13,500 people living by the river " \
             "banks, most of them fishermen."
    pieces, _ = first_segment_pieces([number], 110)
    assert pieces[0].endswith("banks,") or pieces == [number]
    assert not any(p.endswith(("2,", "13,")) for p in pieces)
    abbreviation = ("Dr. Brown met Mr. Smith at the station at nine in the morning and they went to the old "
                    "harbour together. They talked for hours about the boats and the sea and the coming winter.")
    pieces, _ = first_segment_pieces([abbreviation], 120)
    assert pieces[0] == ("Dr. Brown met Mr. Smith at the station at nine in the morning and they went to the old "
                         "harbour together.")
    short_end = ("The harbour was quiet that morning and the boats lay still on the water. Wow. Nobody on the quay "
                 "said a word while the fog came slowly in from the open sea and covered everything.")
    pieces, _ = first_segment_pieces([short_end], 100)
    assert pieces[0] == "The harbour was quiet that morning and the boats lay still on the water."


def test_no_piece_shorter_than_the_minimum():
    text = f"{S1} Short tail here, one more."                       # a cut after S1 leaves 29 characters
    assert first_segment_pieces([text], 90) == ([text], [0])
    early = "Yes. " + S1 + " " + S2                                 # the first sentence end is too early
    pieces, _ = first_segment_pieces([early], 100)
    assert pieces[0] == "Yes. " + S1


def test_growth_keeps_each_piece_within_a_factor_of_the_text_before_it():
    sentences = [f"Sentence number {word} of this paragraph is about as long as the others." for word in (
        "one", "two", "three", "four", "five")]
    text = " ".join(sentences)                                      # 5 x ~70 = 350
    pieces, origins = first_segment_pieces([text, S3], 80, growth=2.0)
    assert _words(pieces) == text.split() + S3.split()
    assert pieces[-1] == S3 and origins[-1] == 1 and set(origins[:-1]) == {0}
    assert len(pieces[0]) <= 80
    for k in range(1, len(pieces) - 1):
        assert len(pieces[k]) <= 2.0 * sum(len(p) for p in pieces[:k]) or k == len(pieces) - 2
    assert len(pieces) - 1 > 2                                      # more than one cut
    assert first_segment_pieces([text], 80, growth=0.0)[0][0] == pieces[0]


def test_digits_count_with_the_verbalizer_weight():
    text = "On 12 March 1984 the ship left the harbour at 6 in the morning. " + S2 + " " + S3
    plain, _ = first_segment_pieces([text], 40)
    weighted, _ = first_segment_pieces([text], 40, digit_weight=4)
    assert plain[0] == "On 12 March 1984 the ship left the harbour at 6 in the morning."   # 64 <= 2 x 40
    assert weighted == [text]                                       # 64 + 3 x 7 digits = 85 > 2 x 40: no candidate
    assert first_segment_pieces([text], 70, digit_weight=4)[0][0] == plain[0]


@pytest.mark.parametrize("text, first", [
    ("¿Qué es eso? No, señor. Si esa familia es pobre y necesita del auxilio de la conferencia, pues darlo si es "
     "posible, o negarlo si no alcanzan para ello los recursos.",
     "¿Qué es eso? No, señor. Si esa familia es pobre y necesita del auxilio de la conferencia,"),
    ("¿Qué es eso? No lo sé, señor, pero la familia es pobre y necesita ayuda. Si esa familia es pobre y necesita "
     "del auxilio de la conferencia, pues darlo.", "¿Qué es eso? No lo sé, señor, pero la familia es pobre y necesita ayuda."),
    ("Quel regard ! Nous le suivîmes sans dire un mot ; il filait devant nous, penaud, la queue entre les jambes, "
     "vers la petite porte du jardin.", "Quel regard ! Nous le suivîmes sans dire un mot ; il filait devant nous, penaud,"),
    ("Nous le suivîmes longtemps sans dire un seul mot, Monsieur ! Il filait devant nous, penaud, la queue entre "
     "les jambes, vers la petite porte.", "Nous le suivîmes longtemps sans dire un seul mot, Monsieur !"),
    # the splitter's sentence ends know » as a closing mark but not «, so a German »...« quote ends at a comma here
    ("»Sobald die Truppen über die Brücke sind, reißen wir sie ein.« Dann gehen wir, und keiner wird die Stadt je "
     "wieder betreten, nie wieder.", "»Sobald die Truppen über die Brücke sind, reißen wir sie ein.« Dann gehen wir,"),
])
def test_languages_with_other_punctuation(text, first):
    pieces, _ = first_segment_pieces([text], 100)
    assert pieces[0] == first and _words(pieces) == text.split()


# ------------------------------------------------------------------------------------------------ the window
def test_a_lookahead_of_zero_leaves_the_next_segment_out_of_the_window():
    engine = make_engine()
    segments = ["First piece.", "Second piece is longer than that, much longer than fifty characters."]
    assert engine._text_window(0, segments, use_context=True)[0] == (
        f"First piece.{TEXT_MARKER} Second piece is longer than that, much longer\n")
    assert engine._text_window(0, segments, use_context=True, lookahead_chars=0) == ("First piece.", 0, 1)
    assert engine._text_window(0, segments, use_context=True, lookahead_chars=10)[0] == (
        f"First piece.{TEXT_MARKER} Second\n")
    assert engine._text_window(1, segments, use_context=True, lookahead_chars=0)[0] == (
        f"First piece.{TEXT_MARKER} {segments[1]}\n")                   # the last segment: nothing changes


# ------------------------------------------------------------------------------------------------ the stream
LONG = " ".join([S1, S2, S3])


def _short_tts(**cfg):
    direct = _FakeDirect()
    settings = dict(stream_model_start_mode="fast", stream_model_first_segment="full",
                    stream_model_first_segment_chars=100, stream_model_first_segment_growth=0.0,
                    stream_model_first_lookahead_chars=0)
    settings.update(cfg)
    tts, calls = _tts([list(range(10, 30)), list(range(40, 50)), list(range(60, 70))], direct, **settings)
    return tts, calls


def test_the_stream_cuts_the_first_piece_in_fast_only():
    tts, calls = _short_tts()
    _collect(tts, [LONG, S3])                                       # server default "full": as before
    assert calls[0]["segments"] == [LONG, S3] and calls[0]["lookahead_chars"] == 50
    calls.clear()
    _collect(tts, [LONG, S3], first_segment="short")
    assert calls[0]["segments"] == [S1, f"{S2} {S3}", S3]
    assert [call["lookahead_chars"] for call in calls] == [0, 50, 50]
    assert [call["forced_prefix"] for call in calls][0] == [3716, 12733]
    calls.clear()
    tts.config.stream_model_first_segment = "short"                 # the server default applies to fast
    _collect(tts, [LONG, S3])
    assert calls[0]["segments"] == [S1, f"{S2} {S3}", S3]
    calls.clear()
    _collect(tts, [LONG, S3], start_mode="natural")                 # ... and never to natural
    assert calls[0]["segments"] == [LONG, S3] and calls[0]["lookahead_chars"] == 50
    with pytest.raises(ValueError, match='first_segment "short" needs start_mode'):
        _collect(tts, [LONG, S3], start_mode="natural", first_segment="short")
    with pytest.raises(ValueError, match="first_segment must be one of"):
        _collect(tts, [LONG, S3], first_segment="tiny")
    calls.clear()
    _collect(tts, [LONG, S3], first_segment="full")
    assert calls[0]["segments"] == [LONG, S3]


def test_the_stream_keeps_segment_controls_aligned_and_the_lookahead_setting():
    tts, calls = _short_tts(stream_model_first_lookahead_chars=20)
    seen = []
    tts._cb0_system_tags = lambda tag, n, *a, controls=None, segment_controls=None: (
        seen.append(segment_controls) or (None, ["tag"] * n))
    _collect(tts, [LONG, S3], first_segment="short", segment_controls=[{"rate": 1}, {"rate": 3}])
    assert seen == [[{"rate": 1}, {"rate": 1}, {"rate": 3}]]
    assert calls[0]["lookahead_chars"] == 0                         # a first window that ends a sentence: none
    calls.clear()
    clause = ("When the fog came in from the open sea, the fishermen pulled their boats onto the shingle; nobody "
              "wanted to be out there at night, not even the old captain who had seen every storm of the last forty "
              "years.")
    _collect(tts, [clause, S3], first_segment="short")
    assert calls[0]["segments"][0].endswith("shingle;")
    assert [call["lookahead_chars"] for call in calls] == [20, 50, 50]    # mid-sentence: the setting


@pytest.mark.parametrize("piece, ends", [
    ("The boats lay still.", True), ("Did they?  ", True), ("«Ainsi soit-il !»", True), ("He said: “Stop.”", True),
    ("They met Dr.", False), ("The boats lay still,", False), ("A list of 3.", False), ("Wait...", False),
    ("", False), ("Nothing at the end", False),
])
def test_ends_sentence(piece, ends):
    assert ends_sentence(piece) is ends


def test_the_stream_counts_digits_as_the_server_split_does_when_it_verbalizes():
    tts, calls = _short_tts(stream_model_first_segment_chars=40)
    text = "On 12 March 1984 the ship left the harbour at 6 in the morning. " + S2

    async def verbalize(segment):
        return segment

    _collect(tts, [text], first_segment="short")
    assert calls[0]["segments"][0] == "On 12 March 1984 the ship left the harbour at 6 in the morning."
    calls.clear()
    _collect(tts, [text], first_segment="short", text_preprocessor=verbalize)
    assert calls[0]["segments"] == [text]


# ------------------------------------------------------------------------------------------------ requests
def test_first_segment_request_errors_are_coded():
    def engine(default="fast"):
        return SimpleNamespace(stream_model=object(),
                               controls=SimpleNamespace(public_by_name={"pause": SimpleNamespace(n_bins=5)}),
                               config=SimpleNamespace(stream_model_start_mode=default))

    assert TTSRequest(text="x").first_segment is None
    with pytest.raises(ValidationError):
        TTSRequest(text="x", model=STREAM_MODEL_NAME, first_segment="tiny")
    ok = TTSRequest(text="x", model=STREAM_MODEL_NAME, first_segment="short")
    assert _streaming_option_error(ok, "mp3") is None and _model_error(ok, engine()) is None
    assert _model_error(TTSRequest(text="x", model=STREAM_MODEL_NAME, start_mode="fast", first_segment="short"),
                        engine("natural")) is None
    error = _streaming_option_error(TTSRequest(text="x", first_segment="short"), "opus")
    assert error.code == "first_segment_unsupported"
    assert _model_error(ok, engine("natural")).code == "start_mode_conflict"
    conflict = TTSRequest(text="x", model=STREAM_MODEL_NAME, start_mode="natural", first_segment="short")
    assert _model_error(conflict, engine()).code == "start_mode_conflict"
    full = TTSRequest(text="x", model=STREAM_MODEL_NAME, start_mode="natural", first_segment="full")
    assert _model_error(full, engine()) is None


def test_predict_refuses_first_segment():
    import asyncio

    with pytest.raises(TTSRequestOptionError) as info:
        asyncio.run(_synthesize(TTSRequest(text="x", first_segment="full")))
    assert info.value.code == "first_segment_unsupported"


def test_settings_from_the_environment(monkeypatch):
    for name in ("STREAM_MODEL_FIRST_SEGMENT", "STREAM_MODEL_FIRST_SEGMENT_CHARS",
                 "STREAM_MODEL_FIRST_SEGMENT_GROWTH", "STREAM_MODEL_FIRST_LOOKAHEAD_CHARS"):
        monkeypatch.delenv(name, raising=False)
    config = ServerConfig()
    assert (config.stream_model_first_segment, config.stream_model_first_segment_chars,
            config.stream_model_first_segment_growth, config.stream_model_first_lookahead_chars) == ("full", 110, 2.0, 50)
    monkeypatch.setenv("STREAM_MODEL_FIRST_SEGMENT", "Short")
    monkeypatch.setenv("STREAM_MODEL_FIRST_SEGMENT_CHARS", "90")
    monkeypatch.setenv("STREAM_MODEL_FIRST_SEGMENT_GROWTH", "0")
    monkeypatch.setenv("STREAM_MODEL_FIRST_LOOKAHEAD_CHARS", "0")
    config = ServerConfig()
    assert (config.stream_model_first_segment, config.stream_model_first_segment_chars,
            config.stream_model_first_segment_growth, config.stream_model_first_lookahead_chars) == ("short", 90, 0.0, 0)
    for name, value in (("STREAM_MODEL_FIRST_SEGMENT", "tiny"), ("STREAM_MODEL_FIRST_SEGMENT_CHARS", "0"),
                        ("STREAM_MODEL_FIRST_SEGMENT_GROWTH", "-1"), ("STREAM_MODEL_FIRST_LOOKAHEAD_CHARS", "x")):
        monkeypatch.setenv(name, value)
        with pytest.raises(ValueError, match=re.escape(name)):
            ServerConfig()
        monkeypatch.delenv(name)
    assert os.environ.get("STREAM_MODEL_FIRST_SEGMENT") is None
