"""A chunk the model gets wrong twice is split in halves and each half is proofread again (PRD line 50).

Everything goes through the real client and the real proofreader; only the Ollama service is faked,
because a real model's answers cannot be made repeatable.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import random
from collections import Counter
from pathlib import Path

import pytest

import coursescribe.proofread as proofread_module
from coursescribe.models import DEFAULT_PROOFREAD_MODEL
from coursescribe.ollama import OllamaClient, OllamaDown
from coursescribe.pipeline import ProofreadBlocked
from coursescribe.proofread import (
    BREAK_MARKER,
    BUSY_MESSAGE,
    TEXT_MARKER,
    TIMEOUT_MESSAGE,
    OllamaProofreader,
    is_lossless,
    split_half,
)
from coursescribe.text import chunk_text, clean_fillers, clean_tics, content_chars, correct_terms
from coursescribe.vocabulary import EMPTY, Vocabulary, apply_fixes, load_vocabulary, parse_vocabulary
from fake_ollama import FakeOllama, Reply

LOST = Reply("这段讲索引。")
SLOW = Reply("晚了", delay=5.0)
CUT = {"done": True, "done_reason": "length"}
RETRY_NOTE_WORDS = "上一次的结果漏掉"


def uniq(n: int, start: int = 0) -> str:
    """n distinct Chinese characters; none is a filler, a tic, punctuation or a term, and the first one tells where a piece sits."""
    return "".join(chr(0x4E00 + start + i) for i in range(n))


def punct(text: str) -> str:
    return "".join(ch + ("，" if (i + 1) % 10 == 0 else "") for i, ch in enumerate(text)) + "。"


GOOD100 = uniq(100, 900)
BAD708 = uniq(708)
GOOD_FIRST = GOOD100[0]
BAD_FIRST = BAD708[0]
TEXT = GOOD100 + "\n" + BAD708  # two chunks at the default 800 characters


def chunk_of(prompt: str) -> str:
    return prompt.rsplit(TEXT_MARKER, 1)[1]


def polish_prompts(fake) -> list[str]:
    return [p for p in fake.prompts if BREAK_MARKER not in p]


def break_prompts(fake) -> list[str]:
    return [p for p in fake.prompts if BREAK_MARKER in p]


def bad_prompts(fake) -> list[str]:
    """The proofreading requests for the bad chunk (the good chunk starts with a different character)."""
    return [p for p in polish_prompts(fake) if chunk_of(p)[0] != GOOD_FIRST]


def saved(checkpoint: Path) -> dict:
    if not checkpoint.exists():
        return {"chunks": {}, "breaks": {}}
    return json.loads(checkpoint.read_text(encoding="utf-8"))


def echo(prompt: str):
    if BREAK_MARKER in prompt:
        return "无"
    return chunk_of(prompt) + "。"


def reject_above(n: int):
    def respond(prompt):
        if BREAK_MARKER in prompt:
            return "无"
        chunk = chunk_of(prompt)
        return LOST if len(chunk) > n else chunk + "。"

    return respond


def bad_range(prompt):
    """Every request about the bad text is rejected; the good chunk is fine."""
    if BREAK_MARKER in prompt:
        return "无"
    chunk = chunk_of(prompt)
    return LOST if chunk[0] != GOOD_FIRST else chunk + "。"


@pytest.fixture
def service():
    made = []

    def start(respond=echo, **kwargs) -> FakeOllama:
        fake = FakeOllama(respond, **kwargs)
        made.append(fake)
        return fake

    yield start
    for fake in made:
        fake.close()


def reader(fake, client_class=OllamaClient, timeout=5.0, **kwargs) -> OllamaProofreader:
    kwargs.setdefault("retry_pause", 0)
    return OllamaProofreader(client_class(fake.url, timeout=timeout), **kwargs)


def run(proofreader, text, checkpoint, progress=None):
    notify = progress.append if progress is not None else (lambda *args: None)
    return proofreader.proofread(text, "model-a", checkpoint, lambda done, total: notify((done, total)))


def faulty(base, kind, at):
    """A responder and a client class: request number ``at`` (from 1, break requests included) fails as ``kind``."""
    count = itertools.count(1)

    def respond(prompt):
        number = next(count)
        if kind == "busy" and number in (at, at + 1):  # the proofreader asks once more after a pause
            return Reply("x", status=500)
        if number == at and kind == "missing":
            return Reply("x", status=404)
        if number == at and kind == "timeout":
            return SLOW
        return base(prompt)

    class Client(OllamaClient):
        calls = 0

        def generate(self, model, prompt):
            Client.calls += 1
            if kind == "down" and Client.calls == at:
                raise OllamaDown("connection lost")
            return super().generate(model, prompt)

    return respond, Client


MESSAGES = {"down": "没有启动", "missing": "model-a", "timeout": TIMEOUT_MESSAGE, "busy": BUSY_MESSAGE}


def assert_blocked_with(kind, exc):
    text = str(exc.value)
    if kind in ("timeout", "busy"):
        assert text == MESSAGES[kind]
    else:
        assert MESSAGES[kind] in text


# --- split_half: the pure cut rule ---


def _ascii_word_char(ch: str) -> bool:
    return ch.isascii() and ch.isalnum()


def _oracle(chunk: str):
    legal = [i for i in range(1, len(chunk)) if not (_ascii_word_char(chunk[i - 1]) and _ascii_word_char(chunk[i]))]
    if not legal:
        return None
    best = min(legal, key=lambda i: (abs(2 * i - len(chunk)), i))
    return chunk[:best], chunk[best:]


class TestSplitHalf:
    def test_an_even_chunk_is_cut_in_the_middle(self):
        assert split_half(uniq(708)) == (uniq(354), uniq(354, 354))

    def test_151_characters_give_75_and_76(self):
        halves = split_half(uniq(151))
        assert halves is not None
        assert (len(halves[0]), len(halves[1])) == (75, 76)
        assert halves[0] + halves[1] == uniq(151)

    def test_a_word_across_the_middle_moves_the_cut_to_the_nearer_edge(self):
        chunk = "甲" * 76 + "Kubernetes" + "乙" * 74
        assert split_half(chunk) == ("甲" * 76, "Kubernetes" + "乙" * 74)

    def test_a_tie_goes_to_the_earlier_cut(self):
        chunk = "甲" * 75 + "abcdefghij" + "乙" * 75
        assert split_half(chunk) == ("甲" * 75, "abcdefghij" + "乙" * 75)

    def test_digits_belong_to_the_word(self):
        chunk = "甲" * 78 + "1234567" + "乙" * 75
        assert split_half(chunk) == ("甲" * 78, "1234567" + "乙" * 75)

    def test_the_only_legal_cut_at_an_edge_leaves_no_empty_half(self):
        assert split_half("a" * 150 + "甲") == ("a" * 150, "甲")
        assert split_half("甲" + "a" * 150) == ("甲", "a" * 150)

    @pytest.mark.parametrize("chunk", ["a" * 151, "x1" * 100], ids=["letters", "letters-and-digits"])
    def test_a_chunk_that_cannot_be_cut_gives_none(self, chunk):
        assert split_half(chunk) is None

    def test_a_space_is_a_place_to_cut(self):
        assert split_half("甲" * 80 + " " + "乙" * 79) == ("甲" * 80, " " + "乙" * 79)

    @staticmethod
    def _random_chunk(rng: random.Random, low: int, high: int, longest_word: int) -> str:
        target = rng.randint(low, high)
        parts: list[str] = []
        size = 0
        while size < target:
            kind = rng.choice(["cjk", "cjk", "ascii", "space", "comma"])
            if kind == "cjk":
                piece = "".join(chr(0x4E00 + rng.randrange(2000)) for _ in range(rng.randint(1, 40)))
            elif kind == "ascii":
                piece = "".join(rng.choice("abcXYZ0129") for _ in range(rng.randint(1, longest_word)))
            elif kind == "space":
                piece = " "
            else:
                piece = "，"
            parts.append(piece)
            size += len(piece)
        return "".join(parts)

    def test_property_nothing_is_lost_no_word_is_cut_and_the_cut_is_the_nearest(self):
        rng = random.Random(20261128)
        cut_count = 0
        for _ in range(300):
            chunk = self._random_chunk(rng, 151, 800, 30)
            result = split_half(chunk)
            assert result == _oracle(chunk)
            assert split_half(chunk) == result  # the same answer every time
            if result is not None:
                cut_count += 1
                left, right = result
                assert left + right == chunk and left and right
        assert cut_count > 250  # the generator really produces cuttable chunks

    def test_property_halving_over_and_over_stops_with_small_pieces(self):
        rng = random.Random(77)
        for _ in range(200):
            chunk = self._random_chunk(rng, 151, 1200, 12)
            leaves: list[str] = []

            def descend(piece: str, depth: int) -> None:
                assert depth <= 4, "halving did not stop"
                halves = split_half(piece) if len(piece) > 150 else None
                if halves is None:
                    leaves.append(piece)
                    return
                descend(halves[0], depth + 1)
                descend(halves[1], depth + 1)

            descend(chunk, 0)
            assert "".join(leaves) == chunk
            assert len(leaves) <= 16
            assert all(len(leaf) <= 150 or split_half(leaf) is None for leaf in leaves)


class TestIsLosslessIsUntouched:
    def test_punctuation_is_accepted(self):
        assert is_lossless(uniq(100), punct(uniq(100)))

    def test_ten_lost_characters_are_rejected(self):
        assert not is_lossless(uniq(100), uniq(100)[:90])


# --- the split flow ---


class TestAcceptedOnTheFirstTwoTries:
    def test_attempt_one(self, service, tmp_path):
        fake = service(echo)
        checkpoint = tmp_path / "c.json"
        result = run(reader(fake), uniq(300), checkpoint)
        assert saved(checkpoint)["chunks"]["0"] == {"text": uniq(300) + "。", "ok": True}
        assert len(polish_prompts(fake)) == 1
        assert (result.unproofread_chunks, result.total_chunks) == (0, 1)

    def test_attempt_two(self, service, tmp_path):
        replies = [LOST]

        def respond(prompt):
            if BREAK_MARKER in prompt:
                return "无"
            return replies.pop(0) if replies else chunk_of(prompt) + "。"

        fake = service(respond)
        checkpoint = tmp_path / "c.json"
        run(reader(fake), uniq(300), checkpoint)
        assert saved(checkpoint)["chunks"]["0"] == {"text": uniq(300) + "。", "ok": True}
        prompts = polish_prompts(fake)
        assert len(prompts) == 2
        assert RETRY_NOTE_WORDS not in prompts[0] and RETRY_NOTE_WORDS in prompts[1]


class TestSplitAfterTwoRejections:
    def test_the_two_halves_are_proofread_and_joined(self, service, tmp_path):
        fake = service(reject_above(400))
        checkpoint = tmp_path / "c.json"
        result = run(reader(fake), TEXT, checkpoint)
        asked = [chunk_of(p) for p in bad_prompts(fake)]
        assert asked == [BAD708, BAD708, uniq(354), uniq(354, 354)]
        notes = [RETRY_NOTE_WORDS in p for p in bad_prompts(fake)]
        assert notes == [False, True, False, False]
        entry = saved(checkpoint)["chunks"]["1"]
        assert entry == {
            "text": uniq(354) + "。" + uniq(354, 354) + "。",
            "ok": True,
            "parts": [
                {"text": uniq(354) + "。", "ok": True, "how": "model"},
                {"text": uniq(354, 354) + "。", "ok": True, "how": "model"},
            ],
        }
        assert (result.unproofread_chunks, result.total_chunks) == (0, 2)
        assert result.markdown == f"{GOOD100}。\n\n{uniq(354)}。\n\n{uniq(354, 354)}。\n"
        assert len(break_prompts(fake)) == 1

    def test_each_half_gets_its_own_two_tries_in_order(self, service, tmp_path):
        left, right = uniq(354), uniq(354, 354)
        seen: Counter = Counter()

        def respond(prompt):
            if BREAK_MARKER in prompt:
                return "无"
            chunk = chunk_of(prompt)
            seen[chunk] += 1
            if len(chunk) > 400 or (chunk == left and seen[chunk] == 1):
                return LOST
            return chunk + "。"

        fake = service(respond)
        checkpoint = tmp_path / "c.json"
        run(reader(fake), TEXT, checkpoint)
        asked = [chunk_of(p) for p in bad_prompts(fake)]
        assert asked == [BAD708, BAD708, left, left, right]
        assert [RETRY_NOTE_WORDS in p for p in bad_prompts(fake)] == [False, True, False, True, False]
        parts = saved(checkpoint)["chunks"]["1"]["parts"]
        assert [(p["text"], p["how"]) for p in parts] == [(left + "。", "model"), (right + "。", "model")]

    def test_only_the_bad_half_is_split_again(self, service, tmp_path):
        def respond(prompt):
            if BREAK_MARKER in prompt:
                return "无"
            chunk = chunk_of(prompt)
            return LOST if chunk[0] == BAD_FIRST and len(chunk) > 200 else chunk + "。"

        fake = service(respond)
        checkpoint = tmp_path / "c.json"
        run(reader(fake), TEXT, checkpoint)
        asked = [chunk_of(p) for p in bad_prompts(fake)]
        assert asked == [BAD708, BAD708, uniq(354), uniq(354), uniq(177), uniq(177, 177), uniq(354, 354)]
        entry = saved(checkpoint)["chunks"]["1"]
        assert [p["text"] for p in entry["parts"]] == [uniq(177) + "。", uniq(177, 177) + "。", uniq(354, 354) + "。"]
        assert entry["text"] == "".join(p["text"] for p in entry["parts"])
        assert entry["ok"] is True

    def test_splitting_goes_down_to_pieces_of_about_90_and_no_further(self, service, tmp_path):
        fake = service(reject_above(100))
        checkpoint = tmp_path / "c.json"
        result = run(reader(fake), TEXT, checkpoint)
        asked = [chunk_of(p) for p in bad_prompts(fake)]
        assert len(asked) == 22  # 2 whole + 2 x 2 halves + 4 x 2 quarters + 8 leaves
        assert min(len(chunk) for chunk in asked) >= 75
        entry = saved(checkpoint)["chunks"]["1"]
        assert [len(p["text"]) - 1 for p in entry["parts"]] == [88, 89] * 4
        assert all(p["ok"] and p["how"] == "model" for p in entry["parts"])
        assert content_chars(entry["text"]) == BAD708
        assert result.unproofread_chunks == 0

    def test_when_everything_is_rejected_the_original_words_stay_and_the_pieces_are_counted(self, service, tmp_path):
        fake = service(bad_range)
        checkpoint = tmp_path / "c.json"
        result = run(reader(fake), TEXT, checkpoint)
        # PRD line 50: 2 + 4 + 8 + 16 for the leaves' two tries, plus one punctuation-only request per leaf.
        assert len(bad_prompts(fake)) == 38
        entry = saved(checkpoint)["chunks"]["1"]
        assert entry["ok"] is False
        assert len(entry["parts"]) == 8
        assert all(p["ok"] is False and p["how"] == "kept" for p in entry["parts"])
        assert entry["text"] == BAD708
        assert "".join(p["text"] for p in entry["parts"]) == BAD708
        assert (result.unproofread_chunks, result.total_chunks) == (8, 2)
        assert content_chars(result.markdown) == content_chars(TEXT)

    @pytest.mark.parametrize("size", [149, 150, 151])
    def test_a_chunk_of_150_or_fewer_is_never_split(self, service, tmp_path, size):
        def respond(prompt):
            if BREAK_MARKER in prompt:
                return "无"
            chunk = chunk_of(prompt)
            return LOST if chunk[0] == BAD_FIRST and len(chunk) > 100 else chunk + "。"

        fake = service(respond)
        checkpoint = tmp_path / "c.json"
        result = run(reader(fake, chunk_chars=200), GOOD100 + "\n" + uniq(size), checkpoint)
        asked = [chunk_of(p) for p in bad_prompts(fake)]
        entry = saved(checkpoint)["chunks"]["1"]
        if size <= 150:
            assert asked == [uniq(size)] * 3  # two tries and the punctuation-only request (PRD line 50)
            assert entry == {"text": uniq(size), "ok": False}
            assert (result.unproofread_chunks, result.total_chunks) == (1, 2)
        else:
            assert [len(chunk) for chunk in asked] == [151, 151, 75, 76]
            assert len(entry["parts"]) == 2 and entry["ok"] is True
            assert result.unproofread_chunks == 0

    def test_a_cut_between_english_words_keeps_the_chunk_exactly(self, service, tmp_path):
        source = uniq(74) + " the cache " + uniq(74)
        fake = service(lambda prompt: "无" if BREAK_MARKER in prompt else (LOST if len(chunk_of(prompt)) > 150 else chunk_of(prompt)))
        checkpoint = tmp_path / "c.json"
        run(reader(fake), source, checkpoint)
        entry = saved(checkpoint)["chunks"]["0"]
        assert entry["ok"] is True and len(entry["parts"]) == 2
        assert entry["text"] == source  # the model added no punctuation here; one space at the seam, not two
        assert set(entry["parts"][0]) == {"text", "ok", "how"}

    def test_a_part_that_failed_makes_the_entry_failed(self, service, tmp_path):
        def respond(prompt):
            if BREAK_MARKER in prompt:
                return "无"
            chunk = chunk_of(prompt)
            if len(chunk) > 100 or chunk[0] == chr(0x4E00 + 354 + 88):
                return LOST
            return chunk + "。"

        fake = service(respond)
        checkpoint = tmp_path / "c.json"
        result = run(reader(fake), TEXT, checkpoint)
        entry = saved(checkpoint)["chunks"]["1"]
        assert [p["ok"] for p in entry["parts"]].count(False) == 1
        assert entry["ok"] == all(p["ok"] for p in entry["parts"]) and entry["ok"] is False
        assert all(set(p) == {"text", "ok", "how"} for p in entry["parts"])
        failed = [p for p in entry["parts"] if not p["ok"]][0]
        assert failed["how"] == "kept" and failed["text"] == uniq(89, 442)
        assert (result.unproofread_chunks, result.total_chunks) == (1, 2)
        assert content_chars(result.markdown) == content_chars(TEXT)

    def test_a_piece_accepted_while_the_rest_fail_is_not_the_all_failed_error(self, service, tmp_path):
        def respond(prompt):
            if BREAK_MARKER in prompt:
                return "无"
            chunk = chunk_of(prompt)
            return LOST if len(chunk) > 100 or chunk[0] != BAD_FIRST else chunk + "。"

        fake = service(respond)
        checkpoint = tmp_path / "c.json"
        result = run(reader(fake), BAD708, checkpoint)
        assert (result.unproofread_chunks, result.total_chunks) == (7, 1)
        assert content_chars(result.markdown) == BAD708
        assert checkpoint.exists()

    def test_when_not_one_piece_is_accepted_nothing_is_written_and_the_task_waits(self, service, tmp_path):
        fake = service(lambda prompt: LOST)
        checkpoint = tmp_path / "c.json"
        with pytest.raises(ProofreadBlocked, match="一段都没有成功"):
            run(reader(fake), BAD708, checkpoint)
        assert not checkpoint.exists()


class TestRejectionKinds:
    @pytest.mark.parametrize(
        "bad",
        [LOST, Reply("   "), Reply("x", status=400), Reply("好", fields=CUT)],
        ids=["lost-text", "empty", "plain-error", "cut-off"],
    )
    def test_a_plain_error_or_a_bad_answer_is_a_rejected_try(self, service, tmp_path, bad):
        def respond(prompt):
            if BREAK_MARKER in prompt:
                return "无"
            chunk = chunk_of(prompt)
            return bad if len(chunk) > 400 else chunk + "。"

        fake = service(respond)
        checkpoint = tmp_path / "c.json"
        result = run(reader(fake), TEXT, checkpoint)
        assert len(bad_prompts(fake)) == 4
        assert len(saved(checkpoint)["chunks"]["1"]["parts"]) == 2
        assert result.markdown == f"{GOOD100}。\n\n{uniq(354)}。\n\n{uniq(354, 354)}。\n"


class TestServiceErrorsInsideAHalf:
    @pytest.mark.parametrize("kind", ["down", "missing", "timeout", "busy"])
    @pytest.mark.parametrize("position", ["left-first-try", "right-first-try", "left-second-try"])
    def test_the_task_waits_and_the_chunk_is_asked_again_from_scratch(self, service, tmp_path, kind, position):
        left = uniq(354)
        seen: Counter = Counter()

        def base(prompt):
            if BREAK_MARKER in prompt:
                return "无"
            chunk = chunk_of(prompt)
            seen[chunk] += 1
            if len(chunk) > 400:
                return LOST
            if position == "left-second-try" and chunk == left and seen[chunk] == 1:
                return LOST
            return chunk + "。"

        # requests: 1 good chunk, 2-3 whole, 4 left first, 5 right first or left second
        at = 4 if position == "left-first-try" else 5
        respond, client_class = faulty(base, kind, at)
        checkpoint = tmp_path / "c.json"
        with pytest.raises(ProofreadBlocked) as caught:
            run(reader(service(respond), client_class, timeout=0.5), TEXT, checkpoint)
        assert_blocked_with(kind, caught)
        state = saved(checkpoint)
        assert set(state["chunks"]) == {"0"} and state["chunks"]["0"]["ok"] is True

        fresh = service(reject_above(400))
        resumed = run(reader(fresh), TEXT, checkpoint)
        assert all(chunk_of(p)[0] != GOOD_FIRST for p in polish_prompts(fresh))
        clean = service(reject_above(400))
        assert resumed.markdown == run(reader(clean), TEXT, tmp_path / "clean.json").markdown

    def test_one_busy_answer_inside_a_half_is_asked_again_without_using_a_try(self, service, tmp_path):
        count = itertools.count(1)

        def once(prompt):  # only one 500, not two: the second request must succeed
            return Reply("x", status=500) if next(count) == 4 else reject_above(400)(prompt)

        fake = service(once)
        checkpoint = tmp_path / "c.json"
        result = run(reader(fake), TEXT, checkpoint)
        asked = polish_prompts(fake)
        assert len(asked) == 6  # good chunk, 2 whole, the 500, its repeat, the right half
        assert asked[3] == asked[4] and RETRY_NOTE_WORDS not in asked[4]
        assert result.markdown == f"{GOOD100}。\n\n{uniq(354)}。\n\n{uniq(354, 354)}。\n"
        assert len(saved(checkpoint)["chunks"]["1"]["parts"]) == 2


class TestResumeAndRepeat:
    FLOWS = {"split-and-accept": reject_above(400), "everything-rejected": bad_range}

    @pytest.mark.parametrize("flow", list(FLOWS))
    @pytest.mark.parametrize("kind", ["down", "missing", "busy"])
    def test_stopping_at_any_request_and_resuming_gives_the_uninterrupted_result(self, service, tmp_path, flow, kind):
        base = self.FLOWS[flow]
        reference_fake = service(base)
        reference = run(reader(reference_fake), TEXT, tmp_path / "ref.json")
        reference_state = saved(tmp_path / "ref.json")
        polish_total = len(polish_prompts(reference_fake))
        request_total = len(reference_fake.prompts)
        for at in range(1, request_total + 1):
            checkpoint = tmp_path / f"{kind}-{at}.json"
            respond, client_class = faulty(base, kind, at)
            with pytest.raises(ProofreadBlocked) as caught:
                run(reader(service(respond), client_class), TEXT, checkpoint)
            assert_blocked_with(kind, caught)
            keys = set(saved(checkpoint)["chunks"])
            expected = set() if at == 1 else ({"0"} if at <= polish_total else {"0", "1"})
            assert keys == expected, f"stopped at request {at}"

            fresh = service(base)
            resumed = run(reader(fresh), TEXT, checkpoint)
            if "0" in expected:
                assert all(chunk_of(p)[0] != GOOD_FIRST for p in polish_prompts(fresh)), at
            assert resumed.markdown == reference.markdown, at
            assert (resumed.unproofread_chunks, resumed.total_chunks) == (
                reference.unproofread_chunks,
                reference.total_chunks,
            ), at
            state = saved(checkpoint)
            assert state["chunks"] == reference_state["chunks"], at
            assert state["breaks"] == reference_state["breaks"], at

    @pytest.mark.parametrize("at", [2, 3, 4, 5])
    def test_a_timeout_at_a_split_request_is_resumed_cleanly(self, service, tmp_path, at):
        reference = run(reader(service(reject_above(400))), TEXT, tmp_path / "ref.json")
        respond, client_class = faulty(reject_above(400), "timeout", at)
        checkpoint = tmp_path / "c.json"
        with pytest.raises(ProofreadBlocked) as caught:
            run(reader(service(respond), client_class, timeout=0.5), TEXT, checkpoint)
        assert_blocked_with("timeout", caught)
        assert "1" not in saved(checkpoint)["chunks"]
        assert run(reader(service(reject_above(400))), TEXT, checkpoint).markdown == reference.markdown

    @pytest.mark.parametrize("flow", list(FLOWS))
    def test_running_again_on_a_finished_checkpoint_asks_nothing(self, service, tmp_path, flow):
        checkpoint = tmp_path / "c.json"
        first = run(reader(service(self.FLOWS[flow])), TEXT, checkpoint)
        before = checkpoint.read_bytes()
        fake = service(self.FLOWS[flow])
        second = run(reader(fake), TEXT, checkpoint)
        assert fake.prompts == []
        assert [path for _, path, _ in fake.log] == ["/api/tags"]
        assert second.markdown == first.markdown
        assert (second.unproofread_chunks, second.total_chunks) == (first.unproofread_chunks, first.total_chunks)
        assert checkpoint.read_bytes() == before

    def test_the_entry_is_written_once_after_all_its_pieces(self, service, tmp_path):
        checkpoint = tmp_path / "c.json"
        snapshots: list[set] = []

        def respond(prompt):
            if BREAK_MARKER not in prompt and chunk_of(prompt)[0] != GOOD_FIRST:
                snapshots.append(set(saved(checkpoint)["chunks"]))
            return reject_above(400)(prompt)

        run(reader(service(respond)), TEXT, checkpoint)
        assert snapshots == [{"0"}] * 4
        assert len(saved(checkpoint)["chunks"]["1"]["parts"]) == 2

    def test_checkpoints_from_before_the_split_load_as_they_are(self, service, tmp_path):
        text = GOOD100 + "\n" + uniq(100, 300)
        checkpoint = tmp_path / "c.json"
        run(reader(service(echo), chunk_chars=150), text, checkpoint)
        state = saved(checkpoint)
        state["chunks"]["1"] = {"text": uniq(100, 300), "ok": False}  # what the old program wrote
        checkpoint.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")

        fake = service(echo)
        result = run(reader(fake, chunk_chars=150), text, checkpoint)
        assert polish_prompts(fake) == []  # an old failed entry is final, not asked again
        assert (result.unproofread_chunks, result.total_chunks) == (1, 2)
        assert saved(checkpoint)["chunks"]["0"] == state["chunks"]["0"]

    def test_an_old_checkpoint_with_every_chunk_done_asks_nothing(self, service, tmp_path):
        text = GOOD100 + "\n" + uniq(100, 300)
        checkpoint = tmp_path / "c.json"
        run(reader(service(echo), chunk_chars=150), text, checkpoint)
        state = saved(checkpoint)
        assert all("parts" not in entry for entry in state["chunks"].values())
        fake = service(echo)
        result = run(reader(fake, chunk_chars=150), text, checkpoint)
        assert fake.prompts == []
        assert result.unproofread_chunks == 0


class TestProgress:
    @pytest.mark.parametrize("flow", [reject_above(400), bad_range, reject_above(100)], ids=["split", "all-rejected", "deep"])
    def test_progress_counts_chunks_never_pieces(self, service, tmp_path, flow):
        seen: list = []
        run(reader(service(flow)), TEXT, tmp_path / "c.json", seen)
        assert seen == [(1, 2), (2, 2)]

    def test_progress_after_an_interruption_continues_without_repeating_or_overshooting(self, service, tmp_path):
        checkpoint = tmp_path / "c.json"
        respond, client_class = faulty(reject_above(400), "down", 2)
        first: list = []
        with pytest.raises(ProofreadBlocked):
            run(reader(service(respond), client_class), TEXT, checkpoint, first)
        assert first == [(1, 2)]
        second: list = []
        run(reader(service(reject_above(400))), TEXT, checkpoint, second)
        assert second == [(1, 2), (2, 2)]


class TestPiecesAreTidiedLikeWholeChunks:
    """What is stored for an accepted piece is the tidied reply, whichever try or split it came from."""

    STAGES = ["attempt-1", "attempt-2", "after-split"]

    @staticmethod
    def _model(stage, mutate):
        calls: Counter = Counter()

        def respond(prompt):
            if BREAK_MARKER in prompt:
                return "无"
            chunk = chunk_of(prompt)
            calls[chunk] += 1
            if stage == "after-split" and len(chunk) > 150:
                return LOST
            if stage == "attempt-2" and calls[chunk] == 1:
                return LOST
            return mutate(chunk)

        return respond

    @staticmethod
    def _stored(checkpoint):
        entry = saved(checkpoint)["chunks"]["0"]
        return entry, ([p["text"] for p in entry["parts"]] if "parts" in entry else [entry["text"]])

    @pytest.mark.parametrize("stage", STAGES)
    def test_a_fix_from_the_word_list_the_model_undid_is_put_back(self, service, tmp_path, stage):
        words = tmp_path / "词表.txt"
        words.write_bytes("见行 → 践行\n".encode("utf-8"))
        source = "践行" + uniq(200 if stage == "after-split" else 100)
        fake = service(self._model(stage, lambda chunk: chunk.replace("践行", "见行") + "。"))
        checkpoint = tmp_path / "c.json"
        run(reader(fake, vocabulary=lambda: load_vocabulary(words)), source, checkpoint)
        entry, texts = self._stored(checkpoint)
        assert entry["ok"] is True
        if stage == "after-split":
            assert texts == ["践行" + uniq(99) + "。", uniq(101, 99) + "。"]
            assert [p["how"] for p in entry["parts"]] == ["model", "model"]
        else:
            assert texts == ["践行" + uniq(100) + "。"]
            assert "parts" not in entry

    @pytest.mark.parametrize("stage", STAGES)
    def test_a_known_english_spelling_the_model_lowercased_is_put_back(self, service, tmp_path, stage):
        source = "github" + uniq(200 if stage == "after-split" else 100)
        fake = service(self._model(stage, lambda chunk: chunk.replace("GitHub", "github") + "。"))
        checkpoint = tmp_path / "c.json"
        run(reader(fake), source, checkpoint)
        entry, texts = self._stored(checkpoint)
        assert entry["ok"] is True
        assert texts[0].startswith("GitHub") and all("github" not in text for text in texts)
        assert content_chars("".join(texts)) == content_chars(source)

    @pytest.mark.parametrize("stage", STAGES)
    def test_a_filler_the_model_added_is_removed(self, service, tmp_path, stage):
        def mutate(chunk):
            return chunk[:50] + "啊，" + chunk[50:] + "。"

        source = uniq(200 if stage == "after-split" else 100)
        fake = service(self._model(stage, mutate))
        checkpoint = tmp_path / "c.json"
        run(reader(fake), source, checkpoint)
        entry, texts = self._stored(checkpoint)
        assert entry["ok"] is True
        assert all("啊" not in text for text in texts)
        assert content_chars("".join(texts)) == source


class TestUnsplittablePieces:
    def test_a_piece_with_no_place_to_cut_stays_and_its_neighbours_are_still_split(self, service, tmp_path):
        def respond(prompt):
            if BREAK_MARKER in prompt:
                return "无"
            piece = chunk_of(prompt)
            if len(piece) > 150 or set(piece) == {"a"}:
                return LOST
            return piece + "。"

        fake = service(respond)
        checkpoint = tmp_path / "c.json"
        text = GOOD100 + "\n" + uniq(200) + "a" * 200 + uniq(400, 200)
        result = run(reader(fake, chunk_chars=800), text, checkpoint)
        whole = uniq(200) + "a" * 200 + uniq(400, 200)
        counts = Counter(chunk_of(p) for p in bad_prompts(fake))
        assert counts[whole] == 2
        assert counts["a" * 200] == 3  # two tries and the punctuation-only request, no cut, no endless loop (PRD line 50)
        assert sum(counts.values()) == 21
        entry = saved(checkpoint)["chunks"]["1"]
        assert [p["text"] for p in entry["parts"]] == [
            uniq(100) + "。",
            uniq(100, 100) + "。",
            "a" * 200,
            uniq(100, 200) + "。",
            uniq(100, 300) + "。",
            uniq(100, 400) + "。",
            uniq(100, 500) + "。",
        ]
        assert [p["how"] for p in entry["parts"]] == ["model", "model", "kept", "model", "model", "model", "model"]
        assert entry["ok"] is False
        assert (result.unproofread_chunks, result.total_chunks) == (1, 2)
        assert content_chars(result.markdown) == content_chars(text)

    def test_a_long_word_chunk_is_asked_twice_and_kept_without_parts(self, service, tmp_path):
        fake = service(lambda prompt: LOST if BREAK_MARKER not in prompt and chunk_of(prompt)[0] == "a" else echo(prompt))
        checkpoint = tmp_path / "c.json"
        result = run(reader(fake, chunk_chars=400), GOOD100 + "\n" + "a" * 400, checkpoint)
        assert [chunk_of(p) for p in bad_prompts(fake)] == ["a" * 400] * 3  # two tries and the punctuation-only request (PRD line 50)
        assert saved(checkpoint)["chunks"]["1"] == {"text": "a" * 400, "ok": False}
        assert (result.unproofread_chunks, result.total_chunks) == (1, 2)


class TestNoWordIsEverLost:
    def test_property_whatever_the_model_answers(self, service, tmp_path):
        outcomes = ["echo", "echo", "echo", "lost", "empty", "refused", "cut"]
        for seed in range(100):
            rng = random.Random(seed)
            size = rng.randint(151, 800)
            bad = uniq(size)
            text = GOOD100 + "\n" + bad

            def respond(prompt, rng=rng):
                if BREAK_MARKER in prompt:
                    return "无"
                chunk = chunk_of(prompt)
                if chunk[0] == GOOD_FIRST:
                    return chunk + "。"
                outcome = rng.choice(outcomes)
                return {
                    "echo": chunk + "。",
                    "lost": LOST,
                    "empty": Reply("   "),
                    "refused": Reply("x", status=400),
                    "cut": Reply(chunk + "。", fields=CUT),
                }[outcome]

            fake = service(respond)
            checkpoint = tmp_path / f"c{seed}.json"
            seen: list = []
            result = run(reader(fake, chunk_chars=size), text, checkpoint, seen)
            assert seen == [(1, 2), (2, 2)], seed
            assert len(bad_prompts(fake)) <= 38, seed  # 30 tries plus at most 8 punctuation-only requests (PRD line 50)
            assert content_chars(result.markdown) == content_chars(text), seed
            entry = saved(checkpoint)["chunks"]["1"]
            pieces = entry.get("parts") or [entry]
            assert entry["ok"] == all(p["ok"] for p in pieces), seed
            offset = 0
            for piece in pieces:
                body = piece["text"] if not piece["ok"] else piece["text"].replace("。", "")
                assert body == bad[offset : offset + len(body)], (seed, offset)
                offset += len(body)
            assert offset == size, seed
            assert result.unproofread_chunks == sum(not p["ok"] for p in pieces), seed


# --- PRD line 51: a rejected piece is cut at the speech pause nearest the middle ---


def fixed_with_pauses(raw: str, vocabulary: Vocabulary):
    """The function under test, looked up when called, so while it is missing each test fails on its own."""
    found = getattr(proofread_module, "fixed_with_pauses", None)
    assert found is not None, "coursescribe.proofread.fixed_with_pauses does not exist"
    return found(raw, vocabulary)


MARKS_ALWAYS = "，。？！；"
MARKS_ASCII = ",?!;"


def _joined_and_line_ends(raw: str) -> tuple[str, list[int]]:
    """The documented line-joining rule, re-stated: strip each line, a space only between two ASCII letters or digits."""
    out = ""
    ends: list[int] = []
    for line in raw.splitlines():
        line = line.strip()
        sep = " " if out and line and _ascii_word_char(out[-1]) and _ascii_word_char(line[0]) else ""
        out += sep + line
        ends.append(len(out))  # the end of this line's text, before any space put in front of the next line
    return out, ends


def joined(raw: str) -> str:
    return _joined_and_line_ends(raw)[0]


def line_ends(raw: str) -> set[int]:
    return set(_joined_and_line_ends(raw)[1])


def mark_ends(text: str) -> set[int]:
    return {
        i + 1
        for i, ch in enumerate(text)
        if ch in MARKS_ALWAYS
        or (ch in MARKS_ASCII and (i + 1 == len(text) or not _ascii_word_char(text[i + 1])))
    }


def raw_pauses(raw: str) -> list[int]:
    text = joined(raw)
    return sorted(p for p in line_ends(raw) | mark_ends(text) if 0 < p < len(text))


def F(text: str, vocabulary: Vocabulary) -> str:
    """The fixes as they are applied today: the word list first, then the built-in spelling."""
    return correct_terms(apply_fixes(text, vocabulary))


def _qualifying(chunk: str, pauses) -> set[int]:
    n = len(chunk)
    return {
        p
        for p in (pauses or [])
        if 0 < p < n
        and not (_ascii_word_char(chunk[p - 1]) and _ascii_word_char(chunk[p]))
        and 4 * p >= n
        and 4 * (n - p) >= n
    }


def split_oracle(chunk: str, pauses):
    ok = _qualifying(chunk, pauses)
    if not ok:
        return _oracle(chunk)
    n = len(chunk)
    at = min(ok, key=lambda p: (abs(2 * p - n), p))
    return chunk[:at], chunk[at:]


def oracle_asked(piece: str, pauses, limit: int = 150) -> list[str]:
    """What ``reject_above(limit)`` is asked about ``piece``, in order."""
    if len(piece) <= limit:
        return [piece]  # accepted on the first try
    halves = split_oracle(piece, pauses) if len(piece) > 150 else None
    if halves is None:
        return [piece, piece, piece]  # two tries and the punctuation-only request
    cut = len(halves[0])
    return (
        [piece, piece]
        + oracle_asked(halves[0], [p for p in pauses if p < cut], limit)
        + oracle_asked(halves[1], [p - cut for p in pauses if p > cut], limit)
    )


def _random_pauses(rng: random.Random, chunk: str) -> list[int]:
    """Right after a comma, anywhere (in range or not), inside an English word or number, and repeats."""
    n = len(chunk)
    commas = [i + 1 for i, ch in enumerate(chunk) if ch == "，"]
    inside = [i for i in range(1, n) if _ascii_word_char(chunk[i - 1]) and _ascii_word_char(chunk[i])]
    pauses: list[int] = []
    for _ in range(rng.randint(0, 15)):
        kind = rng.choice(["comma", "comma", "anywhere", "inside", "repeat"])
        if kind == "comma" and commas:
            pauses.append(rng.choice(commas))
        elif kind == "inside" and inside:
            pauses.append(rng.choice(inside))
        elif kind == "repeat" and pauses:
            pauses.append(rng.choice(pauses))
        else:
            pauses.append(rng.randrange(-5, n + 6))
    rng.shuffle(pauses)
    return pauses


class TestSplitHalfAtPauses:
    @pytest.mark.parametrize(
        "chunk, expected",
        [
            (uniq(708), (uniq(354), uniq(354, 354))),
            ("甲" * 76 + "Kubernetes" + "乙" * 74, ("甲" * 76, "Kubernetes" + "乙" * 74)),
            ("a" * 150 + "甲", ("a" * 150, "甲")),
            ("a" * 151, None),
        ],
        ids=["even", "word-across-middle", "edge-only", "uncuttable"],
    )
    def test_no_pauses_none_and_an_empty_list_all_keep_the_middle_rule(self, chunk, expected):
        assert split_half(chunk) == expected
        assert split_half(chunk, None) == expected
        assert split_half(chunk, []) == expected

    def test_a_pause_near_the_middle_beats_the_exact_middle(self):
        assert split_half(uniq(200), [90, 150]) == (uniq(90), uniq(110, 90))

    def test_a_tie_goes_to_the_earlier_pause_whatever_the_order_given(self):
        assert split_half(uniq(200), [105, 95]) == (uniq(95), uniq(105, 95))

    def test_on_an_odd_length_the_pause_just_past_the_middle_is_nearer(self):
        assert split_half(uniq(201), [99, 101]) == (uniq(101), uniq(100, 101))

    @pytest.mark.parametrize(
        "size, pause, expected",
        [
            (200, 50, (uniq(50), uniq(150, 50))),
            (200, 49, (uniq(100), uniq(100, 100))),
            (200, 150, (uniq(150), uniq(50, 150))),
            (200, 151, (uniq(100), uniq(100, 100))),
            (201, 50, (uniq(100), uniq(101, 100))),
            (201, 51, (uniq(51), uniq(150, 51))),
            (201, 151, (uniq(100), uniq(101, 100))),
            (201, 150, (uniq(150), uniq(51, 150))),
        ],
    )
    def test_both_halves_must_be_at_least_a_quarter(self, size, pause, expected):
        assert split_half(uniq(size), [pause]) == expected

    def test_only_pauses_near_an_edge_fall_back_to_the_middle(self):
        result = split_half(uniq(200), [1, 10, 190, 199])
        assert result == (uniq(100), uniq(100, 100))
        assert result == split_half(uniq(200))

    def test_out_of_range_repeated_and_unsorted_pauses_are_ignored_without_error(self):
        assert split_half(uniq(200), [0, 200, -5, 300, 150, 90, 90, 150]) == (uniq(90), uniq(110, 90))
        assert split_half(uniq(200), [0, 200, -100, 10**6]) == (uniq(100), uniq(100, 100))
        assert split_half(uniq(200), (150, 90)) == (uniq(90), uniq(110, 90))

    def test_a_pause_inside_an_english_word_or_number_is_ignored_and_a_word_edge_is_legal(self):
        word = "甲" * 95 + "abcdefghij" + "乙" * 95
        assert split_half(word, [100]) == ("甲" * 95, "abcdefghij" + "乙" * 95)
        assert split_half(word, [100]) == split_half(word)
        assert split_half(word, [100, 60]) == ("甲" * 60, "甲" * 35 + "abcdefghij" + "乙" * 95)
        assert split_half(word, [100, 105]) == ("甲" * 95 + "abcdefghij", "乙" * 95)
        number = "甲" * 96 + "1234567" + "乙" * 97
        assert split_half(number, [100]) == ("甲" * 96 + "1234567", "乙" * 97)
        assert split_half(number, [100]) == split_half(number)

    @pytest.mark.parametrize(
        "chunk, pauses", [("", [0]), ("a" * 151, [75]), ("x1" * 100, [100])], ids=["empty", "letters", "letters-and-digits"]
    )
    def test_a_pause_never_makes_an_uncuttable_chunk_cuttable(self, chunk, pauses):
        assert split_half(chunk, pauses) is None

    def test_property_the_cut_follows_the_rule_conserves_the_text_and_repeats(self):
        rng = random.Random(20261209)
        pause_cuts = 0
        for i in range(400):
            chunk = TestSplitHalf._random_chunk(rng, 151, 800, 30)
            roll = rng.random()
            pauses = None if roll < 0.05 else ([] if roll < 0.1 else _random_pauses(rng, chunk))
            result = split_half(chunk, pauses)
            assert result == split_oracle(chunk, pauses), i
            assert split_half(chunk, pauses) == result, i
            assert split_half(chunk, []) == split_half(chunk, None) == split_half(chunk) == _oracle(chunk), i
            if result is not None:
                left, right = result
                assert left + right == chunk and left and right, i
                if result != _oracle(chunk):
                    pause_cuts += 1
        assert pause_cuts >= 150  # the generator really offers pauses that win over the middle

    def test_metamorphic_pauses_that_cannot_win_never_change_the_cut(self):
        rng = random.Random(20261211)
        checked = 0
        farther_used = 0
        for i in range(300):
            chunk = TestSplitHalf._random_chunk(rng, 151, 800, 30)
            n = len(chunk)
            pauses = _random_pauses(rng, chunk)
            result = split_half(chunk, pauses)
            if result is None:
                continue
            at = len(result[0])
            chose_a_pause = at in _qualifying(chunk, pauses)
            losers = [rng.randint(-5, 0), rng.randint(n, n + 5)]
            losers += [p for p in range(1, n) if _ascii_word_char(chunk[p - 1]) and _ascii_word_char(chunk[p])]
            losers += [p for p in range(1, n) if (4 * p < n or 4 * (n - p) < n)]
            if chose_a_pause:  # under the middle rule any qualifying pause would win, so farther ones are added only here
                key = abs(2 * at - n)
                farther = [
                    p
                    for p in _qualifying(chunk, range(1, n))
                    if abs(2 * p - n) > key or (abs(2 * p - n) == key and p > at)
                ]
                losers += farther
                farther_used += bool(farther)
            extra = rng.sample(losers, min(len(losers), 10))
            assert split_half(chunk, pauses + extra) == result, i
            if chose_a_pause:
                assert split_half(chunk, [at]) == result, i
            checked += 1
        assert checked > 250
        assert farther_used > 100

    def test_property_halving_at_shifted_pauses_stops_and_loses_nothing(self):
        rng = random.Random(77)
        deep_pause_cuts = [0]
        for i in range(200):
            chunk = TestSplitHalf._random_chunk(rng, 151, 1200, 12)
            pauses = [k + 1 for k, ch in enumerate(chunk) if ch == "，"]
            pauses += [rng.randrange(1, len(chunk)) for _ in range(rng.randint(0, 8))]
            leaves: list[str] = []

            def descend(piece: str, piece_pauses: list[int], depth: int) -> None:
                assert depth <= 12, "halving did not stop"
                halves = split_half(piece, piece_pauses) if len(piece) > 150 else None
                if halves is None:
                    leaves.append(piece)
                    return
                left, right = halves
                cut = len(left)
                assert len(left) < len(piece) and len(right) < len(piece)
                if cut in _qualifying(piece, piece_pauses):
                    assert min(len(left), len(right)) >= -(-len(piece) // 4)
                    if depth >= 1:
                        deep_pause_cuts[0] += 1
                descend(left, [p for p in piece_pauses if p < cut], depth + 1)
                descend(right, [p - cut for p in piece_pauses if p > cut], depth + 1)

            descend(chunk, pauses, 0)
            assert "".join(leaves) == chunk, i
            assert len(leaves) <= len(chunk) // 38 + 1, i
            assert all(len(leaf) <= 150 or split_half(leaf) is None for leaf in leaves), i
        assert deep_pause_cuts[0] > 100  # the shifted lists are really used


# --- the pauses of one chunk, carried through the word list and the built-in spelling ---

CJK_POOL = "甲乙丙丁戊己庚辛见行扣的"
FIX_WORDS = ["vscode", "vs", "code", "github", "git", "hub", "ok", "go", "1", "000", "abc"]
PLAIN_WORDS = ["ok", "go", "1", "000", "abc", "use", "Cache"]  # none is a built-in term
MARK_POOL = "，。？！；,?!;、："
FIXES = [("见行", "践行之道"), ("见行", "践行"), ("甲，乙", "甲乙"), ("丙丁戊", "乙"), ("abc", "ABCD"), ("ok", "OK"), ("甲乙", "甲，乙")]
WIDE_SPACES = ["　", " "]  # ideographic space and no-break space: str.strip() removes both


def _random_line(rng: random.Random, words: list[str], spaces: list[str]) -> str:
    pieces: list[str] = []
    for _ in range(rng.randint(0, 8)):
        kind = rng.choice(["cjk", "cjk", "ascii", "mark", "space"])
        if kind == "cjk":
            pieces.append("".join(rng.choice(CJK_POOL) for _ in range(rng.randint(1, 4))))
        elif kind == "ascii":
            pieces.append(rng.choice(words))
        elif kind == "mark":
            pieces.append(rng.choice(MARK_POOL))
        else:
            pieces.append(rng.choice(spaces))
    line = "".join(pieces)
    if rng.random() < 0.3:
        line = rng.choice(spaces) + line
    if rng.random() < 0.3:
        line += rng.choice(spaces)
    return line


def _random_raw(rng: random.Random, words: list[str], spaces: list[str]) -> str:
    lines = [_random_line(rng, words, spaces) for _ in range(rng.randint(1, 12))]
    raw = lines[0]
    for line in lines[1:]:
        raw += rng.choice(["\n", "\n", "\r\n", "\r"]) + line
    return raw


def _plant(rng: random.Random, raw: str, vocabulary: Vocabulary) -> str:
    """Put a misheard word or a term across a line break (or "甲，乙" whole), so a pause falls inside a fixed region."""
    if vocabulary.fixes and rng.random() < 0.7:
        heard = rng.choice(vocabulary.fixes)[0]
        if "，" in heard:
            piece = heard
        else:
            at = rng.randint(1, len(heard) - 1)
            piece = heard[:at] + rng.choice(["\n", "\r\n"]) + heard[at:]
        where = rng.randint(0, len(raw))
        raw = raw[:where] + piece + raw[where:]
    if rng.random() < 0.6:
        piece = "丙" + rng.choice(["vs\ncode", "vs\r\ncode", "VS\nCode", "vs\ncode"]) + "丁"
        where = rng.randint(0, len(raw))
        raw = raw[:where] + piece + raw[where:]
    return raw


def _strictly_inside(pauses, text: str, word: str, fold: bool = False) -> bool:
    haystack = text.casefold() if fold else text
    start = haystack.find(word)
    while start != -1:
        if any(start < q < start + len(word) for q in pauses):
            return True
        start = haystack.find(word, start + 1)
    return False


class TestFixedWithPauses:
    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("甲乙\n丙丁\n戊", ("甲乙丙丁戊", [2, 4])),
            ("use\nCache", ("use Cache", [3])),
            ("  甲乙  \n 丙丁", ("甲乙丙丁", [2])),
            ("use\n\nCache", ("use Cache", [3])),
        ],
    )
    def test_line_boundaries_are_pauses_before_any_inserted_space(self, raw, expected):
        assert fixed_with_pauses(raw, EMPTY) == expected

    def test_blank_lines_outer_newlines_crlf_and_lone_cr_give_the_same_pauses(self):
        assert fixed_with_pauses("\n甲乙\r\n\r\n丙丁\r戊\n", EMPTY) == ("甲乙丙丁戊", [2, 4])
        assert fixed_with_pauses("\n甲乙\r\n\r\n丙丁\r戊\n", EMPTY) == fixed_with_pauses("甲乙\n丙丁\n戊", EMPTY)

    @pytest.mark.parametrize("mark", list("，。？！；,?!;"))
    def test_each_of_the_nine_marks_gives_a_pause_right_after_it(self, mark):
        assert fixed_with_pauses(f"甲乙{mark}丙丁", EMPTY) == (f"甲乙{mark}丙丁", [3])

    @pytest.mark.parametrize(
        "raw",
        ["版本3.12发布", "你好.再见", "共1,000元", "用a;b分隔", "说ok?go吧", "说ok!Go吧", "好?ok", "甲、乙：丙…丁", "好的。"],
    )
    def test_marks_that_are_not_pauses(self, raw):
        assert fixed_with_pauses(raw, EMPTY) == (raw, [])

    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("好，ok", ("好，ok", [2])),
            ("好, 走", ("好, 走", [2])),
            ("好,走", ("好,走", [2])),
            ("ok? go", ("ok? go", [3])),
            ("真的？！好", ("真的？！好", [3, 4])),
            ("ok,\ngo", ("ok,go", [3])),
        ],
    )
    def test_marks_that_are_pauses_next_to_english(self, raw, expected):
        assert fixed_with_pauses(raw, EMPTY) == expected

    def test_a_lengthening_word_list_fix_shifts_later_pauses(self):
        assert fixed_with_pauses("见行好，丙丁\n戊己", parse_vocabulary("见行 → 践行之道")) == ("践行之道好，丙丁戊己", [6, 8])

    def test_a_shortening_fix_shifts_back_and_a_pause_at_its_start_stays(self):
        assert fixed_with_pauses("甲，丙丁戊己，庚\n辛", parse_vocabulary("丙丁戊 → 乙")) == ("甲，乙己，庚辛", [2, 5, 6])

    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("很好\n见行", ("很好践行之道", [2])),
            ("见行\n很好", ("践行之道很好", [4])),
            ("见行\n见行，好", ("践行之道践行之道，好", [4, 9])),
        ],
        ids=["at-start", "at-end", "end-of-one-is-start-of-next"],
    )
    def test_a_pause_at_the_edge_of_a_replaced_word(self, raw, expected):
        assert fixed_with_pauses(raw, parse_vocabulary("见行 → 践行之道")) == expected

    def test_pauses_at_both_edges_of_a_built_in_term(self):
        assert fixed_with_pauses("好，\nvscode\n好", EMPTY) == ("好，VS Code好", [2, 9])

    def test_a_pause_strictly_inside_a_fixed_word_is_dropped(self):
        assert fixed_with_pauses("见\n行好，走", parse_vocabulary("见行 → 践行之道")) == ("践行之道好，走", [6])
        assert fixed_with_pauses("丙甲，乙丁，戊", parse_vocabulary("甲，乙 → 甲乙")) == ("丙甲乙丁，戊", [5])

    def test_a_same_length_fix_still_drops_the_pause_inside_it(self):
        vocabulary = parse_vocabulary("见行 → 践行")
        assert vocabulary.fixes == (("见行", "践行"),)
        assert fixed_with_pauses("甲\n见\n行好", vocabulary) == ("甲践行好", [1])

    def test_a_fix_that_writes_a_mark_makes_no_pause(self):
        assert fixed_with_pauses("丙甲乙丁", parse_vocabulary("甲乙 → 甲，乙")) == ("丙甲，乙丁", [])

    def test_a_kept_pause_that_a_fix_puts_inside_an_english_word_is_dropped(self):
        assert fixed_with_pauses("扣的\nok", parse_vocabulary("扣的 → code")) == ("codeok", [])

    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("打开vscode，再\n保存", ("打开VS Code，再保存", [10, 11])),
            ("打开vs\ncode，再说", ("打开VS Code，再说", [10])),
            ("打开VS\nCode，再说", ("打开VS Code，再说", [10])),
        ],
        ids=["lengthening", "same-length-with-a-pause-inside", "already-spelled-right"],
    )
    def test_built_in_term_fixes_shift_or_drop_pauses(self, raw, expected):
        assert fixed_with_pauses(raw, EMPTY) == expected

    def test_word_list_then_term_fixes_compose(self):
        assert fixed_with_pauses("见行用vscode，好", parse_vocabulary("见行 → 践行之道")) == ("践行之道用VS Code，好", [13])

    @pytest.mark.parametrize(
        "raw, expected", [("", ("", [])), (" \n\r\n\t ", ("", [])), ("甲乙丙", ("甲乙丙", []))], ids=["empty", "blank", "no-pause"]
    )
    def test_nothing_to_cut_at(self, raw, expected):
        assert fixed_with_pauses(raw, EMPTY) == expected

    def test_property_text_is_unchanged_and_each_pause_separates_the_same_words_as_before_the_fixes(self):
        rng = random.Random(51)
        dropped = changed = inside_jianxing = inside_term = 0
        for i in range(500):
            vocabulary = Vocabulary((), tuple(rng.sample(FIXES, rng.randint(0, 4))))
            raw = _plant(rng, _random_raw(rng, FIX_WORDS, [" "]), vocabulary)
            fixed, pauses = fixed_with_pauses(raw, vocabulary)
            whole = joined(raw)
            before = raw_pauses(raw)
            assert fixed == F(whole, vocabulary), i
            assert pauses == sorted(set(pauses)) and all(0 < p < len(fixed) for p in pauses), i
            assert all(not (_ascii_word_char(fixed[p - 1]) and _ascii_word_char(fixed[p])) for p in pauses), i
            for p in pauses:
                assert any(
                    F(whole[:q], vocabulary) == fixed[:p] and F(whole[q:], vocabulary) == fixed[p:] for q in before
                ), (i, p)
            assert fixed_with_pauses(raw, vocabulary) == (fixed, pauses), i
            dropped += len(pauses) < len(before)
            changed += fixed != whole and bool(pauses)
            inside_jianxing += dict(vocabulary.fixes).get("见行") == "践行" and _strictly_inside(before, whole, "见行")
            inside_term += _strictly_inside(before, whole, "vs code", fold=True)
        assert dropped > 100
        assert changed > 150
        assert inside_jianxing > 20
        assert inside_term > 20

    def test_property_with_nothing_to_fix_every_line_break_and_mark_pause_is_found(self):
        rng = random.Random(52)
        wide_at_an_edge = 0
        for i in range(500):
            raw = _random_raw(rng, PLAIN_WORDS, [" ", *WIDE_SPACES])
            whole = joined(raw)
            assert correct_terms(whole) == whole, i
            assert fixed_with_pauses(raw, EMPTY) == (whole, raw_pauses(raw)), i
            wide_at_an_edge += any(line[:1] in WIDE_SPACES or line[-1:] in WIDE_SPACES for line in raw.splitlines())
        assert wide_at_an_edge > 50


# --- the proofreading flow cuts at pauses ---

P400_RAW = "\n".join(
    [uniq(60, 0), uniq(40, 60), uniq(80, 100), uniq(50, 180), uniq(70, 230), uniq(20, 300), uniq(80, 320)]
)  # joins to uniq(400), with line pauses at 60, 100, 180, 230, 300, 320
P400_ASKED = [
    uniq(400), uniq(400), uniq(180), uniq(180), uniq(100), uniq(80, 100),
    uniq(220, 180), uniq(220, 180), uniq(120, 180), uniq(100, 300),
]

# Recorded by running the release before this change (commit 18f633d) and never recomputed.
GOLDEN_PROMPT_SHA = "70a6058b15e6c2189f9c518fae737cec5e58006c43de0308fa4d46e7059b27f5"
GOLDEN_FINGERPRINT = "32a28614f314c87a51a0bae1e16d78f052c8b52c5c3386af48822ca2715ed0c3"
_OLD_PARTS = [uniq(100, 0), uniq(100, 100), uniq(100, 200), uniq(100, 300)]  # middle cuts at 200, then 100
OLD_CHECKPOINT = {
    "fingerprint": "78184caa8666be957614b1b3c9351c4c433122aaeb9f686e755b5ec9a6eb31ec",
    "chunks": {
        "0": {
            "text": "".join(part + "。" for part in _OLD_PARTS),
            "ok": True,
            "parts": [{"text": part + "。", "ok": True, "how": "model"} for part in _OLD_PARTS],
        }
    },
    "breaks": {"0/0": []},
    "v": 2,
}
OLD_MARKDOWN = f"{_OLD_PARTS[0]}。{_OLD_PARTS[1]}。\n\n{_OLD_PARTS[2]}。{_OLD_PARTS[3]}。\n"


def _with_pauses_inserted(rng: random.Random, size: int, marks: list[str], chance: float) -> str:
    """uniq(size) with a mark after some characters: never first, never last, never two in a row."""
    body = uniq(size)
    out = body[0]
    for ch in body[1:]:
        if out[-1] not in marks and rng.random() < chance:
            out += rng.choice(marks)
        out += ch
    return out


def _pause_cuts_under_a_right_half(piece, pauses, depth=0, is_right=False, parent_is_right=False) -> int:
    """Cuts at a qualifying pause in pieces at depth 2 or more whose parent was itself a right half."""
    if len(piece) <= 150:
        return 0
    left, right = split_oracle(piece, pauses)
    cut = len(left)
    here = int(depth >= 2 and parent_is_right and cut in _qualifying(piece, pauses))
    return (
        here
        + _pause_cuts_under_a_right_half(left, [p for p in pauses if p < cut], depth + 1, False, is_right)
        + _pause_cuts_under_a_right_half(right, [p - cut for p in pauses if p > cut], depth + 1, True, is_right)
    )


class TestTheFlowCutsAtPauses:
    @pytest.mark.parametrize("kind", ["comma", "line"])
    def test_a_rejected_chunk_is_cut_at_the_pause_not_the_middle(self, service, tmp_path, kind):
        fake = service(reject_above(200))
        checkpoint = tmp_path / "c.json"
        if kind == "comma":
            text = uniq(130) + "，" + uniq(170, 130)
            result = run(reader(fake), text, checkpoint)
            assert [chunk_of(p) for p in polish_prompts(fake)] == [text, text, uniq(130) + "，", uniq(170, 130)]
            assert saved(checkpoint)["chunks"]["0"] == {
                "text": uniq(130) + "，。" + uniq(170, 130) + "。",
                "ok": True,
                "parts": [
                    {"text": uniq(130) + "，。", "ok": True, "how": "model"},
                    {"text": uniq(170, 130) + "。", "ok": True, "how": "model"},
                ],
            }
            assert result.markdown == f"{uniq(130)}，。{uniq(170, 130)}。\n"
        else:
            text = uniq(130) + "\n" + uniq(170, 130)
            result = run(reader(fake), text, checkpoint)
            assert [chunk_of(p) for p in polish_prompts(fake)] == [uniq(300), uniq(300), uniq(130), uniq(170, 130)]
            parts = saved(checkpoint)["chunks"]["0"]["parts"]
            assert [p["text"] for p in parts] == [uniq(130) + "。", uniq(170, 130) + "。"]
            assert result.markdown == f"{uniq(130)}。{uniq(170, 130)}。\n"

    @pytest.mark.parametrize("between", ["\n", "\n，，，\n"], ids=["plain", "filtered-between"])
    def test_each_chunk_is_split_with_its_own_pauses(self, service, tmp_path, between):
        second = uniq(130, 300) + "，" + uniq(170, 430)
        text = uniq(300) + between + second
        fake = service(reject_above(200))
        checkpoint = tmp_path / "c.json"
        result = run(reader(fake, chunk_chars=301), text, checkpoint)
        assert [chunk_of(p) for p in polish_prompts(fake)] == [
            uniq(300), uniq(300), uniq(150), uniq(150, 150),
            second, second, uniq(130, 300) + "，", uniq(170, 430),
        ]
        assert (result.total_chunks, result.unproofread_chunks) == (2, 0)
        assert set(saved(checkpoint)["chunks"]) == {"0", "1"}

    def test_second_level_splits_use_the_shifted_pauses(self, service, tmp_path):
        fake = service(reject_above(160))
        checkpoint = tmp_path / "c.json"
        run(reader(fake), P400_RAW, checkpoint)
        assert [chunk_of(p) for p in polish_prompts(fake)] == P400_ASKED
        state = saved(checkpoint)
        entry = state["chunks"]["0"]
        assert [p["text"] for p in entry["parts"]] == [
            uniq(100) + "。", uniq(80, 100) + "。", uniq(120, 180) + "。", uniq(100, 300) + "。",
        ]
        assert all(p["how"] == "model" for p in entry["parts"]) and entry["ok"] is True
        # the checkpoint keeps its shape; pauses are never stored
        assert set(state) == {"fingerprint", "chunks", "breaks", "v"} and state["v"] == 2
        assert set(entry) == {"text", "ok", "parts"}
        assert all(set(p) == {"text", "ok", "how"} for p in entry["parts"])

    def test_property_deep_splits_shift_pauses_correctly_at_every_depth(self, service, tmp_path):
        rng = random.Random(20261210)
        reach = 0
        for index in range(60):
            raw = _with_pauses_inserted(rng, rng.randint(400, 1200), ["\n", "，"], 1 / 25)
            assert clean_fillers(clean_tics(raw)) == raw, index
            assert len(chunk_text(raw, 2000)) == 1, index
            fixed, pauses = fixed_with_pauses(raw, EMPTY)
            fake = service(reject_above(150))
            result = run(reader(fake, chunk_chars=2000), raw, tmp_path / f"a{index}.json")
            assert [chunk_of(p) for p in polish_prompts(fake)] == oracle_asked(fixed, pauses, 150), index
            assert content_chars(result.markdown) == content_chars(raw), index
            assert result.unproofread_chunks == 0, index
            reach += _pause_cuts_under_a_right_half(fixed, pauses)
        assert reach > 30

    def test_the_middle_is_used_when_the_only_pause_is_near_an_edge(self, service, tmp_path):
        fake = service(reject_above(200))
        checkpoint = tmp_path / "c.json"
        run(reader(fake), uniq(20) + "\n" + uniq(280, 20), checkpoint)
        assert [chunk_of(p) for p in polish_prompts(fake)] == [uniq(300), uniq(300), uniq(150), uniq(150, 150)]
        assert [p["text"] for p in saved(checkpoint)["chunks"]["0"]["parts"]] == [uniq(150) + "。", uniq(150, 150) + "。"]

    def test_the_middle_is_used_when_the_only_pause_is_inside_a_word_list_fix(self, service, tmp_path):
        words = tmp_path / "词表.txt"
        words.write_bytes("见行 → 践行之道\n".encode("utf-8"))
        fake = service(reject_above(200))
        checkpoint = tmp_path / "c.json"
        run(reader(fake, vocabulary=lambda: load_vocabulary(words)), uniq(149) + "见\n行" + uniq(150, 149), checkpoint)
        sent = uniq(149) + "践行之道" + uniq(150, 149)
        assert [chunk_of(p) for p in polish_prompts(fake)] == [sent, sent, uniq(149) + "践行", "之道" + uniq(150, 149)]
        assert [p["text"] for p in saved(checkpoint)["chunks"]["0"]["parts"]] == [
            uniq(149) + "践行。", "之道" + uniq(150, 149) + "。",
        ]

    def test_an_uncuttable_run_next_to_a_pause_keeps_the_last_resort(self, service, tmp_path):
        def respond(prompt):
            if BREAK_MARKER in prompt:
                return "无"
            piece = chunk_of(prompt)
            return LOST if len(piece) > 150 or set(piece) == {"a"} else piece + "。"

        fake = service(respond)
        checkpoint = tmp_path / "c.json"
        text = uniq(150) + "，" + "a" * 200 + uniq(249, 150)
        result = run(reader(fake), text, checkpoint)
        asked = [chunk_of(p) for p in polish_prompts(fake)]
        entry = saved(checkpoint)["chunks"]["0"]
        assert [p["text"] for p in entry["parts"]] == [
            uniq(75) + "。", uniq(75, 75) + "，。", "a" * 200,
            uniq(24, 150) + "。", uniq(112, 174) + "。", uniq(113, 286) + "。",
        ]
        assert [p["how"] for p in entry["parts"]] == ["model", "model", "kept", "model", "model", "model"]
        assert entry["ok"] is False
        assert Counter(asked)["a" * 200] == 3
        assert len(asked) == 18
        assert (result.unproofread_chunks, result.total_chunks) == (1, 1)
        assert content_chars(result.markdown) == content_chars(text)

    def test_the_whole_chunk_prompt_and_the_fingerprint_are_unchanged(self, service, tmp_path):
        words = tmp_path / "词表.txt"
        words.write_bytes("见行 → 践行\n".encode("utf-8"))
        fake = service(echo)
        checkpoint = tmp_path / "c.json"
        run(reader(fake, vocabulary=lambda: load_vocabulary(words)), "我们用vscode，\n打开github，见行\n很重要", checkpoint)
        first = polish_prompts(fake)[0]
        assert chunk_of(first) == "我们用VS Code，打开GitHub，践行很重要"
        assert hashlib.sha256(first.encode()).hexdigest() == GOLDEN_PROMPT_SHA
        assert saved(checkpoint)["fingerprint"] == GOLDEN_FINGERPRINT

    def test_a_checkpoint_written_by_the_current_release_loads_and_asks_nothing(self, service, tmp_path):
        checkpoint = tmp_path / "c.json"
        checkpoint.write_text(json.dumps(OLD_CHECKPOINT, ensure_ascii=False, indent=2), encoding="utf-8")
        fake = service(reject_above(160))
        result = run(reader(fake), P400_RAW, checkpoint)
        assert fake.prompts == []
        assert result.markdown == OLD_MARKDOWN
        assert saved(checkpoint)["chunks"] == OLD_CHECKPOINT["chunks"]  # the old middle-cut parts stay as they are

    @pytest.mark.parametrize("kind", ["down", "missing", "busy"])
    def test_stopping_at_any_request_of_a_pause_split_and_resuming_gives_the_uninterrupted_result(self, service, tmp_path, kind):
        base = reject_above(160)
        reference_fake = service(base)
        reference = run(reader(reference_fake), P400_RAW, tmp_path / "ref.json")
        reference_state = saved(tmp_path / "ref.json")
        assert [chunk_of(p) for p in polish_prompts(reference_fake)] == P400_ASKED
        assert len(reference_fake.prompts) == 11
        for at in range(1, 12):
            checkpoint = tmp_path / f"{kind}-{at}.json"
            respond, client_class = faulty(base, kind, at)
            with pytest.raises(ProofreadBlocked) as caught:
                run(reader(service(respond), client_class), P400_RAW, checkpoint)
            assert_blocked_with(kind, caught)
            assert set(saved(checkpoint)["chunks"]) == (set() if at <= 10 else {"0"}), at
            resumed = run(reader(service(base)), P400_RAW, checkpoint)
            assert resumed.markdown == reference.markdown, at
            assert (resumed.unproofread_chunks, resumed.total_chunks) == (
                reference.unproofread_chunks,
                reference.total_chunks,
            ), at
            state = saved(checkpoint)
            assert state["chunks"] == reference_state["chunks"], at
            assert state["breaks"] == reference_state["breaks"], at

    @pytest.mark.parametrize("at", range(2, 11))
    def test_a_timeout_inside_a_pause_split_is_resumed_cleanly(self, service, tmp_path, at):
        base = reject_above(160)
        reference_fake = service(base)
        reference = run(reader(reference_fake), P400_RAW, tmp_path / "ref.json")
        assert [chunk_of(p) for p in polish_prompts(reference_fake)] == P400_ASKED
        respond, client_class = faulty(base, "timeout", at)
        checkpoint = tmp_path / "c.json"
        with pytest.raises(ProofreadBlocked) as caught:
            run(reader(service(respond), client_class, timeout=0.5), P400_RAW, checkpoint)
        assert_blocked_with("timeout", caught)
        assert set(saved(checkpoint)["chunks"]) == set()
        resumed = run(reader(service(base)), P400_RAW, checkpoint)
        assert resumed.markdown == reference.markdown
        assert (resumed.unproofread_chunks, resumed.total_chunks) == (reference.unproofread_chunks, reference.total_chunks)
        assert saved(checkpoint)["chunks"] == saved(tmp_path / "ref.json")["chunks"]
        assert saved(checkpoint)["breaks"] == saved(tmp_path / "ref.json")["breaks"]

    def test_running_again_on_a_finished_pause_split_asks_nothing(self, service, tmp_path):
        checkpoint = tmp_path / "c.json"
        first_fake = service(reject_above(160))
        first = run(reader(first_fake), P400_RAW, checkpoint)
        assert [chunk_of(p) for p in polish_prompts(first_fake)] == P400_ASKED
        before = checkpoint.read_bytes()
        fake = service(reject_above(160))
        second = run(reader(fake), P400_RAW, checkpoint)
        assert fake.prompts == []
        assert [path for _, path, _ in fake.log] == ["/api/tags"]
        assert second.markdown == first.markdown
        assert (second.unproofread_chunks, second.total_chunks) == (first.unproofread_chunks, first.total_chunks)
        assert checkpoint.read_bytes() == before

    def test_a_long_chunk_with_a_pause_every_seven_characters_is_cut_only_at_pauses(self, service, tmp_path):
        text = "".join(uniq(6, 6 * i) + "，" for i in range(250))
        fake = service(reject_above(150))
        checkpoint = tmp_path / "c.json"
        result = run(reader(fake, chunk_chars=2000), text, checkpoint)
        parts = saved(checkpoint)["chunks"]["0"]["parts"]
        assert [(len(p["text"]) - 1) // 7 for p in parts] == [15, 16, 15, 16, 15, 16, 16, 16] * 2
        assert all(p["text"].endswith("，。") and len(p["text"]) - 1 <= 150 and p["how"] == "model" for p in parts)
        assert len(polish_prompts(fake)) == 46  # 15 cut pieces asked twice, 16 leaves asked once
        assert content_chars(result.markdown) == content_chars(text)

    def test_property_nothing_is_lost_on_text_with_commas_and_line_breaks(self, service, tmp_path):
        outcomes = ["echo", "echo", "echo", "lost", "empty", "refused", "cut"]
        runs_with_a_pause_cut = 0
        for seed in range(100):
            rng = random.Random(seed)
            text = _with_pauses_inserted(rng, rng.randint(151, 800), ["\n", "，", ","], 1 / 15)
            fixed, pauses = fixed_with_pauses(text, EMPTY)

            def respond(prompt, rng=rng):
                if BREAK_MARKER in prompt:
                    return "无"
                chunk = chunk_of(prompt)
                if chunk[0] == GOOD_FIRST:  # an always-accepted chunk, so a run where every bad piece fails still finishes
                    return chunk + "。"
                return {
                    "echo": chunk + "。",
                    "lost": LOST,
                    "empty": Reply("   "),
                    "refused": Reply("x", status=400),
                    "cut": Reply(chunk + "。", fields=CUT),
                }[rng.choice(outcomes)]

            fake = service(respond)
            checkpoint = tmp_path / f"c{seed}.json"
            seen: list = []
            # The good chunk goes after the text: the text has its own line breaks, and chunk_text packs whole
            # lines, so a good chunk in front would take the text's first lines with it.
            result = run(reader(fake, chunk_chars=len(text) + 1), text + "\n" + GOOD100, checkpoint, seen)
            assert seen == [(1, 2), (2, 2)], seed
            assert content_chars(result.markdown) == content_chars(text + GOOD100), seed
            entry = saved(checkpoint)["chunks"]["0"]
            pieces = entry.get("parts") or [entry]
            assert entry["ok"] == all(p["ok"] for p in pieces), seed
            target = content_chars(text)
            offset = 0
            for piece in pieces:
                body = content_chars(piece["text"] if not piece["ok"] else piece["text"].replace("。", ""))
                assert body == target[offset : offset + len(body)], (seed, offset)
                offset += len(body)
            assert offset == len(target), seed
            assert result.unproofread_chunks == sum(not p["ok"] for p in pieces), seed
            asked = [chunk_of(p) for p in bad_prompts(fake)]
            leaves = len(joined(text)) // 38 + 1
            assert len(asked) <= 2 * (2 * leaves - 1) + leaves, seed
            assert all(len(piece) >= 38 for piece in asked), seed
            runs_with_a_pause_cut += any(fixed.find(piece) in pauses for piece in asked)
        assert runs_with_a_pause_cut > 30


@pytest.mark.integration
def test_real_ollama_proofreads_both_halves_of_a_pause_cut_chunk(tmp_path):
    raw = (
        "今天我们来讲怎么用代码编辑器打开一个项目文件夹首先在电脑上找到编辑器的图标双击打开它"
        "接着在左上角的菜单里选择打开文件夹再选中你放项目的目录点确定之后左边就会出现一棵文件树"
        "里面列出了项目里所有的文件和子文件夹你可以点开任何一个文件看它的内容也可以直接在里面修改"
        "，改完以后记得保存\n"
        "保存的快捷键在不同的电脑上不太一样一般是按住控制键再按字母S如果文件名旁边的小圆点消失了"
        "就说明已经保存好了接下来我们看看怎么在编辑器里搜索内容在菜单里找到搜索或者直接按快捷键"
        "会弹出一个输入框输入你要找的词编辑器会把所有出现的地方都标出来方便你一个一个查看"
    )
    fixed, pauses = fixed_with_pauses(raw, EMPTY)
    halves = split_half(fixed, pauses)
    assert halves is not None
    assert len(halves[0]) in pauses
    client = OllamaClient()
    try:
        installed = client.models()
    except OllamaDown:
        pytest.fail("Ollama is not running. Start Ollama, then run this test again.")
    model = DEFAULT_PROOFREAD_MODEL
    if model not in installed:
        pytest.fail(f"Model {model} is missing. Run: ollama pull {model}")
    try:
        for index, half in enumerate(halves):
            result = OllamaProofreader(client).proofread(half, model, tmp_path / f"{index}.json", lambda d, t: None)
            assert result.unproofread_chunks == 0
            assert is_lossless(half, result.markdown)
    finally:
        client.unload(model)
