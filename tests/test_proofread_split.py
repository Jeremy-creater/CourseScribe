"""A chunk the model gets wrong twice is split in halves and each half is proofread again (PRD line 50).

Everything goes through the real client and the real proofreader; only the Ollama service is faked,
because a real model's answers cannot be made repeatable.
"""

from __future__ import annotations

import itertools
import json
import random
from collections import Counter
from pathlib import Path

import pytest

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
from coursescribe.text import content_chars
from coursescribe.vocabulary import load_vocabulary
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
