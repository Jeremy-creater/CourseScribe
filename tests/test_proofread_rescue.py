"""A smallest piece the model got wrong twice gets one punctuation-only request (PRD line 50).

The reply is accepted only if it holds exactly the same letters and digits as the piece (same_content),
adds no formatting, and is whole. Everything goes through the real client and the real proofreader;
only the Ollama service is faked, because a real model's answers cannot be made repeatable.
"""

from __future__ import annotations

import random
from collections import Counter

import pytest

from coursescribe.models import DEFAULT_PROOFREAD_MODEL
from coursescribe.ollama import OllamaClient, OllamaDown
from coursescribe.pipeline import ProofreadBlocked
from coursescribe.proofread import BREAK_MARKER, TEXT_MARKER, OllamaProofreader, same_content
from coursescribe.text import content_chars
from coursescribe.vocabulary import load_vocabulary
from fake_ollama import Reply
from test_proofread_split import (  # noqa: F401  (service is a fixture)
    BAD708,
    CUT,
    GOOD100,
    GOOD_FIRST,
    LOST,
    MESSAGES,
    RETRY_NOTE_WORDS,
    SLOW,
    TEXT,
    assert_blocked_with,
    bad_prompts,
    chunk_of,
    faulty,
    polish_prompts,
    punct,
    reader,
    reject_above,
    run,
    saved,
    service,
    uniq,
)

P = uniq(100, 300)  # a 100-character piece, small enough to be a smallest piece at once
TWO_CHUNKS = GOOD100 + "\n" + P


def scripted(*steps):
    """Requests about the second chunk get ``steps`` one after another, then the last one again.

    A step is a Reply, a string, or a function of the text asked about. The first chunk is always fine.
    """
    queue = list(steps)

    def respond(prompt):
        if BREAK_MARKER in prompt:
            return "无"
        chunk = chunk_of(prompt)
        if chunk[0] == GOOD_FIRST:
            return chunk + "。"
        step = queue.pop(0) if len(queue) > 1 else queue[0]
        return step(chunk) if callable(step) else step

    return respond


def third_time_punct():
    """For every distinct piece of the bad text: the first two requests lose text, the third punctuates."""
    seen: Counter = Counter()

    def respond(prompt):
        if BREAK_MARKER in prompt:
            return "无"
        chunk = chunk_of(prompt)
        if chunk[0] == GOOD_FIRST:
            return chunk + "。"
        seen[chunk] += 1
        return LOST if seen[chunk] < 3 else punct(chunk)

    return respond


def run_chunks(service, tmp_path, respond, text=TWO_CHUNKS, chunk_chars=150, **kwargs):
    fake = service(respond)
    checkpoint = tmp_path / "c.json"
    result = run(reader(fake, chunk_chars=chunk_chars, **kwargs), text, checkpoint)
    return fake, checkpoint, result


# --- same_content: the strict, pure comparison ---


class TestSameContent:
    @pytest.mark.parametrize(
        ("original", "reply"),
        [
            ("今天我们讲数据库索引", "今天，我们讲数据库索引。"),
            ("use the cache", "use  the\ncache."),
            ("共１２３条", "共１２３条，"),
            ("ＡＢＣ", "ＡＢＣ。"),
        ],
    )
    def test_punctuation_and_spacing_are_ignored(self, original, reply):
        assert same_content(original, reply)

    @pytest.mark.parametrize(
        ("original", "reply"),
        [
            ("共１２３条", "共123条"),
            ("ＡＢＣ", "ABC"),
            ("Python", "python"),
            ("GitHub", "github"),
        ],
        ids=["fullwidth-digits", "fullwidth-letters", "case-python", "case-github"],
    )
    def test_width_and_case_are_changes_too(self, original, reply):
        assert not same_content(original, reply)

    @pytest.mark.parametrize(
        ("original", "reply"),
        [
            ("今天我们讲数据库索引", "今天我们讲数据库索印"),
            ("今天我们讲数据库索引", "今天我们讲数据库索"),
            ("今天我们讲数据库索引", "今天我们讲数据库索引引"),
            ("甲乙", "乙甲"),
            ("共3条", "共三条"),
            ("我们用 Kubernetes 部署", "我们用 kubernetes 部署"),
            ("共3条", "共３条"),
        ],
        ids=["substituted", "dropped", "added", "reordered", "digit-to-word", "case-flipped", "fullwidth-digit"],
    )
    def test_a_one_character_change_is_rejected(self, original, reply):
        assert not same_content(original, reply)

    @pytest.mark.parametrize(
        ("original", "reply"),
        [("今天嗯我们", "今天我们"), ("克劳德", "Claude"), ("好", "")],
        ids=["filler-removed", "term-written-in-english", "everything-lost"],
    )
    def test_nothing_beyond_punctuation_is_tolerated(self, original, reply):
        assert not same_content(original, reply)

    def test_empty_texts(self):
        assert same_content("", "，。")
        assert not same_content("", "a")

    def test_formatting_marks_are_not_content_here(self):
        # They are refused by a separate check in the flow (RS-3), not by this comparison.
        assert same_content("今天", "**今天**")

    def test_property_punctuation_never_matters_and_any_letter_or_digit_edit_does(self):
        rng = random.Random(20261128)
        alphabet = "甲乙丙丁戊己庚辛abcXYZ0123９８ＡＢ"
        marks = "，。！？、；：（）“”… \n\t"
        flips = {"a": "A", "b": "B", "c": "C", "X": "x", "Y": "y", "Z": "z", "0": "０", "1": "１", "2": "２", "3": "３"}
        checked = 0
        for _ in range(300):
            text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 60)))
            assert same_content(text, text)
            dotted = "".join(ch + (rng.choice(marks) if rng.random() < 0.4 else "") for ch in text)
            assert same_content(text, dotted) and same_content(dotted, text)
            assert same_content(dotted, dotted + rng.choice(marks))
            other = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 60)))
            assert same_content(text, other) == same_content(other, text)
            if not text:
                continue
            at = rng.randrange(len(text))
            assert not same_content(text, text[:at] + text[at + 1 :])  # one deleted
            assert not same_content(text, text[:at] + rng.choice("甲乙丙") + text[at:])  # one inserted
            if text[at] in flips:
                assert not same_content(text, text[:at] + flips[text[at]] + text[at + 1 :])  # case or width
                checked += 1
            swapped = "丁" if text[at] != "丁" else "戊"
            assert not same_content(text, text[:at] + swapped + text[at + 1 :])  # one substituted
        assert checked > 50  # the generator really produces letters and digits to flip


# --- the rescue in the flow ---


class TestRescueAccepted:
    def test_a_punctuation_only_reply_is_accepted_and_counted_as_proofread(self, service, tmp_path):
        fake, checkpoint, result = run_chunks(service, tmp_path, scripted(LOST, LOST, punct(P)))
        assert len(bad_prompts(fake)) == 3
        assert saved(checkpoint)["chunks"]["1"] == {"text": punct(P), "ok": True}  # an unsplit chunk has no parts
        assert (result.unproofread_chunks, result.total_chunks) == (0, 2)
        assert punct(P) in result.markdown
        assert content_chars(result.markdown) == content_chars(TWO_CHUNKS)

    @pytest.mark.parametrize(
        ("steps", "calls"),
        [((lambda c: c + "。",), 1), ((LOST, lambda c: c + "。"), 2), ((LOST, LOST, punct(P)), 3)],
        ids=["first-try", "second-try", "rescue"],
    )
    def test_the_extra_request_comes_only_after_two_rejections(self, service, tmp_path, steps, calls):
        fake, checkpoint, result = run_chunks(service, tmp_path, scripted(*steps))
        asked = bad_prompts(fake)
        assert len(asked) == calls
        assert [RETRY_NOTE_WORDS in p for p in asked] == [False, True, False][:calls]
        assert saved(checkpoint)["chunks"]["1"]["ok"] is True
        assert result.unproofread_chunks == 0

    def test_the_request_asks_for_punctuation_only_and_carries_the_piece(self, service, tmp_path):
        fake, _, _ = run_chunks(service, tmp_path, scripted(LOST, LOST, punct(P)))
        third = bad_prompts(fake)[2]
        head = third.rsplit(TEXT_MARKER, 1)[0]
        assert "标点" in head and "不改" in head
        assert RETRY_NOTE_WORDS not in head
        assert chunk_of(third) == P

    def test_formatting_that_is_already_in_the_source_is_allowed(self, service, tmp_path):
        source = uniq(40) + " `npm` " + uniq(40, 40)

        def reply(chunk):
            return chunk.replace(" `npm` ", "， `npm` ") + "。"

        _, checkpoint, result = run_chunks(service, tmp_path, scripted(LOST, LOST, reply), text=GOOD100 + "\n" + source)
        entry = saved(checkpoint)["chunks"]["1"]
        assert entry["ok"] is True and "`npm`" in entry["text"]
        assert content_chars(entry["text"]) == content_chars(source)
        assert result.unproofread_chunks == 0

    def test_formatting_the_source_did_not_have_is_refused_even_next_to_a_good_reply(self, service, tmp_path):
        source = uniq(40) + " `npm` " + uniq(40, 40)

        def reply(chunk):
            return chunk.replace(uniq(40, 40), "**" + uniq(40, 40) + "**") + "。"

        _, checkpoint, result = run_chunks(service, tmp_path, scripted(LOST, LOST, reply), text=GOOD100 + "\n" + source)
        entry = saved(checkpoint)["chunks"]["1"]
        assert entry["ok"] is False and entry["text"] == source
        assert result.unproofread_chunks == 1

    def test_a_busy_answer_during_the_rescue_is_asked_again_and_is_not_a_second_rescue(self, service, tmp_path):
        fake, checkpoint, result = run_chunks(
            service, tmp_path, scripted(LOST, LOST, Reply("x", status=500), punct(P))
        )
        asked = bad_prompts(fake)
        assert len(asked) == 4 and asked[2] == asked[3]
        assert saved(checkpoint)["chunks"]["1"] == {"text": punct(P), "ok": True}
        assert result.unproofread_chunks == 0


REJECTED = {
    "one-character-changed": lambda p: punct(p[:50] + chr(0x6000) + p[51:]),
    "empty": lambda p: Reply(""),
    "blank": lambda p: Reply("   "),
    "truncated": lambda p: punct(p[:90]),
    "extra-text": lambda p: "好的，以下是：" + punct(p),
    "reordered": lambda p: punct(p[50:] + p[:50]),
    "bold": lambda p: "**" + punct(p),
    "heading": lambda p: "# " + punct(p),
    "list": lambda p: "- " + punct(p),
    "code": lambda p: "`" + punct(p),
    "quote": lambda p: "> " + punct(p),
    "filler-appended": lambda p: punct(p) + "嗯",
    "tic-appended": lambda p: punct(p) + "对吧",
    "term-in-english": lambda p: punct(p[:10] + "word" + p[14:]),
    "refused": lambda p: Reply("x", status=400),
    "cut-off": lambda p: Reply(punct(p), fields=CUT),
}


class TestRescueRejected:
    @pytest.mark.parametrize("name", list(REJECTED))
    def test_the_rule_cleaned_original_stays_and_there_is_no_second_rescue(self, service, tmp_path, name):
        reply = REJECTED[name](P)
        fake, checkpoint, result = run_chunks(service, tmp_path, scripted(LOST, LOST, reply))
        assert len(bad_prompts(fake)) == 3
        assert saved(checkpoint)["chunks"]["1"] == {"text": P, "ok": False}
        assert (result.unproofread_chunks, result.total_chunks) == (1, 2)
        assert content_chars(result.markdown) == content_chars(TWO_CHUNKS)

    @pytest.mark.parametrize("word", ["kubernetes", "KUBERNETES"])
    def test_a_changed_case_is_a_change(self, service, tmp_path, word):
        source = uniq(40) + " Kubernetes " + uniq(40, 40)
        fake, checkpoint, _ = run_chunks(
            service, tmp_path, scripted(LOST, LOST, lambda c: c.replace("Kubernetes", word) + "。"), text=GOOD100 + "\n" + source
        )
        sent = chunk_of(bad_prompts(fake)[0])
        assert len(bad_prompts(fake)) == 3
        assert saved(checkpoint)["chunks"]["1"] == {"text": sent, "ok": False}

    def test_a_changed_width_is_a_change(self, service, tmp_path):
        source = uniq(40) + "１２３" + uniq(40, 40)
        fake, checkpoint, _ = run_chunks(
            service, tmp_path, scripted(LOST, LOST, lambda c: c.replace("１２３", "123") + "。"), text=GOOD100 + "\n" + source
        )
        sent = chunk_of(bad_prompts(fake)[0])
        assert len(bad_prompts(fake)) == 3
        assert saved(checkpoint)["chunks"]["1"] == {"text": sent, "ok": False}

    def test_a_word_list_fix_the_model_undoes_is_not_accepted_in_the_rescue(self, service, tmp_path):
        words = tmp_path / "词表.txt"
        words.write_bytes("见行 → 践行\n".encode("utf-8"))
        source = "践行" + uniq(100)
        fake, checkpoint, _ = run_chunks(
            service,
            tmp_path,
            scripted(LOST, LOST, lambda c: c.replace("践行", "见行") + "。"),
            text=GOOD100 + "\n" + source,
            vocabulary=lambda: load_vocabulary(words),
        )
        assert len(bad_prompts(fake)) == 3
        entry = saved(checkpoint)["chunks"]["1"]
        assert entry == {"text": "践行" + uniq(100), "ok": False}

    def test_property_whatever_the_rescue_answers_no_word_is_lost_and_nothing_is_asked_twice(self, service, tmp_path):
        rng = random.Random(20261129)
        ascii_piece = uniq(40) + " Kubernetes " + uniq(40, 40)
        pieces = [P, ascii_piece]
        good = [
            lambda p: punct(p) if p == P else p.replace(" Kubernetes ", "， Kubernetes ") + "。",
        ]
        bad = [
            lambda p: punct(p[:50] + chr(0x6000) + p[51:]),
            lambda p: "**" + punct(p),
            lambda p: punct(p) + "嗯",
            lambda p: punct(p[:-10]),
            lambda p: Reply("   "),
            lambda p: Reply("x", status=400),
            lambda p: Reply(punct(p), fields=CUT),
        ]
        current: dict = {}

        def respond(prompt):
            if BREAK_MARKER in prompt:
                return "无"
            chunk = chunk_of(prompt)
            if chunk[0] == GOOD_FIRST:
                return chunk + "。"
            current["asked"] += 1
            if current["asked"] < 3:
                return LOST
            return current["make"](chunk)

        fake = service(respond)
        accepted = 0
        for flow in range(120):
            piece = pieces[flow % 2]
            current.update(asked=0, make=rng.choice(good * 7 + bad))
            fake.prompts.clear()
            checkpoint = tmp_path / f"c{flow}.json"
            text = GOOD100 + "\n" + piece
            result = run(reader(fake, chunk_chars=150), text, checkpoint)
            assert len(bad_prompts(fake)) == 3, flow
            entry = saved(checkpoint)["chunks"]["1"]
            sent = chunk_of(bad_prompts(fake)[0])
            if entry["ok"]:
                accepted += 1
                assert content_chars(entry["text"]) == content_chars(sent), flow
            else:
                assert entry == {"text": sent, "ok": False}, flow
            assert content_chars(result.markdown) == content_chars(text), flow
            assert result.unproofread_chunks == (0 if entry["ok"] else 1), flow
        assert 5 < accepted < 100  # both outcomes really happen


class TestRescueIsTidied:
    """The decision is made on the raw reply; the text that is kept is tidied like any other reply (PRD)."""

    def test_a_filler_the_piece_already_has_is_removed_once_the_reply_is_accepted(self, service, tmp_path):
        source = uniq(50) + "啊" + uniq(50, 50)
        reply = uniq(50) + "啊，" + uniq(50, 50) + "。"
        _, checkpoint, result = run_chunks(service, tmp_path, scripted(LOST, LOST, reply), text=GOOD100 + "\n" + source)
        assert saved(checkpoint)["chunks"]["1"] == {"text": uniq(50) + "，" + uniq(50, 50) + "。", "ok": True}
        assert (result.unproofread_chunks, result.total_chunks) == (0, 2)

    def test_a_tic_the_piece_already_has_is_removed_once_the_reply_is_accepted(self, service, tmp_path):
        source = uniq(50) + "对吧" + uniq(50, 50)
        reply = uniq(50) + "对吧，" + uniq(50, 50) + "。"
        _, checkpoint, result = run_chunks(service, tmp_path, scripted(LOST, LOST, reply), text=GOOD100 + "\n" + source)
        entry = saved(checkpoint)["chunks"]["1"]
        assert entry == {"text": uniq(50) + "，" + uniq(50, 50) + "。", "ok": True}
        assert result.unproofread_chunks == 0

    def test_a_line_break_in_the_reply_does_not_reach_the_stored_text(self, service, tmp_path):
        reply = punct(P[:50]) + "\n" + punct(P[50:])
        _, checkpoint, _ = run_chunks(service, tmp_path, scripted(LOST, LOST, reply))
        entry = saved(checkpoint)["chunks"]["1"]
        assert entry == {"text": punct(P[:50]) + punct(P[50:]), "ok": True}

    def test_a_filler_added_by_the_reply_is_refused_not_cleaned_into_a_match(self, service, tmp_path):
        _, checkpoint, result = run_chunks(service, tmp_path, scripted(LOST, LOST, punct(P) + "嗯"))
        assert saved(checkpoint)["chunks"]["1"] == {"text": P, "ok": False}
        assert result.unproofread_chunks == 1

    def test_a_word_list_fix_already_in_the_piece_stays(self, service, tmp_path):
        words = tmp_path / "词表.txt"
        words.write_bytes("见行 → 践行\n".encode("utf-8"))
        source = "践行" + uniq(100)
        _, checkpoint, _ = run_chunks(
            service,
            tmp_path,
            scripted(LOST, LOST, lambda c: c.replace("践行", "践行，") + "。"),
            text=GOOD100 + "\n" + source,
            vocabulary=lambda: load_vocabulary(words),
        )
        entry = saved(checkpoint)["chunks"]["1"]
        assert entry["ok"] is True and "践行" in entry["text"] and "见行" not in entry["text"]

    def test_a_known_spelling_stays_in_its_known_form(self, service, tmp_path):
        source = "github" + uniq(100)
        fake, checkpoint, _ = run_chunks(
            service, tmp_path, scripted(LOST, LOST, lambda c: c.replace("GitHub", "github") + "。"), text=GOOD100 + "\n" + source
        )
        entry = saved(checkpoint)["chunks"]["1"]
        assert entry["text"].startswith("GitHub") and "github" not in entry["text"]


class TestRescueOnSplitPieces:
    def test_every_smallest_piece_gets_exactly_one_rescue_and_no_other_piece_does(self, service, tmp_path):
        fake, checkpoint, result = run_chunks(service, tmp_path, third_time_punct(), text=TEXT, chunk_chars=800)
        counts = Counter(chunk_of(p) for p in bad_prompts(fake))
        by_size = {size: sorted({n for chunk, n in counts.items() if len(chunk) == size}) for size in {len(c) for c in counts}}
        assert by_size == {708: [2], 354: [2], 177: [2], 88: [3], 89: [3]}
        assert sum(counts.values()) == 38
        entry = saved(checkpoint)["chunks"]["1"]
        assert len(entry["parts"]) == 8
        assert all(part["how"] == "rescue" and part["ok"] is True for part in entry["parts"])
        assert entry["ok"] is True
        assert content_chars(entry["text"]) == BAD708
        assert (result.unproofread_chunks, result.total_chunks) == (0, 2)

    def test_mixed_outcomes_inside_one_chunk(self, service, tmp_path):
        starts = {}
        offset = 0
        for size in [88, 89] * 4:
            starts[BAD708[offset]] = len(starts)
            offset += size
        seen: Counter = Counter()

        def respond(prompt):
            if BREAK_MARKER in prompt:
                return "无"
            chunk = chunk_of(prompt)
            if chunk[0] == GOOD_FIRST:
                return chunk + "。"
            if len(chunk) > 100:
                return LOST
            seen[chunk] += 1
            leaf = starts[chunk[0]]
            if leaf in (0, 1, 5, 6, 7):
                return chunk + "。"
            if leaf in (2, 3):
                return LOST if seen[chunk] < 3 else punct(chunk)
            return LOST

        fake, checkpoint, result = run_chunks(service, tmp_path, respond, text=TEXT, chunk_chars=800)
        entry = saved(checkpoint)["chunks"]["1"]
        assert [part["how"] for part in entry["parts"]] == ["model", "model", "rescue", "rescue", "kept", "model", "model", "model"]
        assert entry["ok"] is False
        assert (result.unproofread_chunks, result.total_chunks) == (1, 2)
        assert entry["parts"][4]["text"] == BAD708[88 + 89 + 88 + 89 : 88 + 89 + 88 + 89 + 88]
        assert entry["text"] == "".join(part["text"] for part in entry["parts"])
        assert content_chars(result.markdown) == content_chars(TEXT)


class TestSmallestPieces:
    def test_a_one_character_chunk_is_rescued_like_any_other(self, service, tmp_path):
        _, checkpoint, result = run_chunks(
            service, tmp_path, scripted(LOST, LOST, "甲。"), text=GOOD100 + "\n甲", chunk_chars=100
        )
        assert saved(checkpoint)["chunks"]["1"] == {"text": "甲。", "ok": True}
        assert result.unproofread_chunks == 0

    def test_a_piece_with_no_place_to_cut_is_asked_three_times_and_kept(self, service, tmp_path):
        fake, checkpoint, result = run_chunks(
            service, tmp_path, scripted(LOST), text=GOOD100 + "\n" + "a" * 200, chunk_chars=200
        )
        assert [chunk_of(p) for p in bad_prompts(fake)] == ["a" * 200] * 3
        assert saved(checkpoint)["chunks"]["1"] == {"text": "a" * 200, "ok": False}
        assert (result.unproofread_chunks, result.total_chunks) == (1, 2)


def _third_time_baseline(service, tmp_path):
    fake = service(third_time_punct())
    checkpoint = tmp_path / "base.json"
    result = run(reader(fake), TEXT, checkpoint)
    return result, saved(checkpoint), len(fake.prompts)


class TestServiceErrorsDuringTheRescue:
    @pytest.mark.parametrize("kind", ["down", "missing", "timeout", "busy"])
    def test_the_task_waits_and_the_chunk_is_asked_again_from_scratch(self, service, tmp_path, kind):
        # requests: 1 good chunk, 2-3 the two tries, 4 the rescue
        respond, client_class = faulty(scripted(LOST), kind, 4)
        checkpoint = tmp_path / "c.json"
        with pytest.raises(ProofreadBlocked) as caught:
            run(reader(service(respond), client_class, timeout=0.5, chunk_chars=150), TWO_CHUNKS, checkpoint)
        assert_blocked_with(kind, caught)
        state = saved(checkpoint)
        assert set(state["chunks"]) == {"0"}

        fresh = service(scripted(lambda c: c + "。"))
        result = run(reader(fresh, chunk_chars=150), TWO_CHUNKS, checkpoint)
        assert len(polish_prompts(fresh)) == 1
        assert result.unproofread_chunks == 0

    @pytest.mark.parametrize("kind", ["down", "missing", "timeout", "busy"])
    def test_an_error_at_the_last_request_of_the_last_leaf_keeps_no_partial_entry(self, service, tmp_path, kind):
        baseline, base_state, total = _third_time_baseline(service, tmp_path)
        assert total == 40  # 1 good chunk, 38 for the bad chunk, 1 for the paragraphs
        respond, client_class = faulty(third_time_punct(), kind, 39)
        checkpoint = tmp_path / "c.json"
        with pytest.raises(ProofreadBlocked) as caught:
            run(reader(service(respond), client_class, timeout=0.5), TEXT, checkpoint)
        assert_blocked_with(kind, caught)
        assert set(saved(checkpoint)["chunks"]) == {"0"}

        fresh = service(third_time_punct())
        resumed = run(reader(fresh), TEXT, checkpoint)
        assert all(chunk_of(p)[0] != GOOD_FIRST for p in polish_prompts(fresh))
        assert resumed.markdown == baseline.markdown
        assert saved(checkpoint)["chunks"] == base_state["chunks"]

    @pytest.mark.parametrize("kind", ["down", "missing", "busy"])
    def test_stopping_at_any_request_and_resuming_gives_the_uninterrupted_result(self, service, tmp_path, kind):
        baseline, base_state, total = _third_time_baseline(service, tmp_path)
        for at in range(1, total + 1):
            respond, client_class = faulty(third_time_punct(), kind, at)
            checkpoint = tmp_path / f"{kind}-{at}.json"
            with pytest.raises(ProofreadBlocked) as caught:
                run(reader(service(respond), client_class), TEXT, checkpoint)
            assert_blocked_with(kind, caught)
            keys = set(saved(checkpoint)["chunks"])
            expected = set() if at == 1 else ({"0"} if at < total else {"0", "1"})
            assert keys == expected, f"stopped at request {at}"

            fresh = service(third_time_punct())
            resumed = run(reader(fresh), TEXT, checkpoint)
            if "0" in expected:
                assert all(chunk_of(p)[0] != GOOD_FIRST for p in polish_prompts(fresh)), at
            assert resumed.markdown == baseline.markdown, at
            assert (resumed.unproofread_chunks, resumed.total_chunks) == (baseline.unproofread_chunks, baseline.total_chunks), at
            state = saved(checkpoint)
            assert state["chunks"] == base_state["chunks"] and state["breaks"] == base_state["breaks"], at

    @pytest.mark.parametrize("at", [2, 3, 4, 20, 39])
    def test_a_timeout_at_a_request_is_resumed_cleanly(self, service, tmp_path, at):
        baseline, _, _ = _third_time_baseline(service, tmp_path)
        respond, client_class = faulty(third_time_punct(), "timeout", at)
        checkpoint = tmp_path / "c.json"
        with pytest.raises(ProofreadBlocked) as caught:
            run(reader(service(respond), client_class, timeout=0.5), TEXT, checkpoint)
        assert_blocked_with("timeout", caught)
        assert "1" not in saved(checkpoint)["chunks"]
        assert run(reader(service(third_time_punct())), TEXT, checkpoint).markdown == baseline.markdown


class TestRescueKeepsTheRestOfTheFlow:
    def test_progress_counts_chunks_never_pieces(self, service, tmp_path):
        seen: list = []
        run(reader(service(third_time_punct())), TEXT, tmp_path / "c.json", seen)
        assert seen == [(1, 2), (2, 2)]

    def test_running_again_on_a_finished_checkpoint_asks_nothing(self, service, tmp_path):
        checkpoint = tmp_path / "c.json"
        first = run(reader(service(third_time_punct())), TEXT, checkpoint)
        before = checkpoint.read_bytes()
        fake = service(third_time_punct())
        second = run(reader(fake), TEXT, checkpoint)
        assert fake.prompts == []
        assert second.markdown == first.markdown and checkpoint.read_bytes() == before

    def test_a_rescued_chunk_makes_the_all_failed_error_impossible(self, service, tmp_path):
        # A single chunk, rejected twice and then rescued: it counts as proofread, so the task finishes.
        checkpoint = tmp_path / "c.json"
        fake = service(scripted(LOST, LOST, punct(P)))
        # scripted() answers the first chunk itself, so use the second chunk's text alone
        result = run(reader(fake, chunk_chars=150), P, checkpoint)
        assert (result.unproofread_chunks, result.total_chunks) == (0, 1)
        assert saved(checkpoint)["chunks"]["0"] == {"text": punct(P), "ok": True}

    def test_a_whole_chunk_over_the_split_size_is_split_before_it_is_rescued(self, service, tmp_path):
        # 151 is split into 75 and 76; neither is rescued while the model accepts the halves
        source = uniq(151)
        fake, checkpoint, _ = run_chunks(
            service, tmp_path, reject_above(100), text=GOOD100 + "\n" + source, chunk_chars=200
        )
        assert [len(chunk_of(p)) for p in bad_prompts(fake)] == [151, 151, 75, 76]
        assert [p["how"] for p in saved(checkpoint)["chunks"]["1"]["parts"]] == ["model", "model"]


# --- paired with the fakes above: the real model (manual; marker `integration`) ---


@pytest.mark.integration
def test_real_ollama_rescue_prompt_returns_the_same_words(tmp_path):
    lines = [
        "今天我们来聊聊为什么数据库要建索引因为没有索引的话每次查询都要把整张表从头到尾扫一遍数据一多就会很慢",
        "接着说一下事务的概念简单讲就是一组操作要么全部成功要么全部失败中间不会停在一半这样数据才不会乱",
        "最后看看备份的问题很多人觉得有了主从就不用备份其实误删数据会同步到从库所以备份仍然是必须要做的",
    ]

    class Hurried(OllamaClient):
        """Loses text on the first two requests about each piece, then asks the real model."""

        def __init__(self) -> None:
            super().__init__()
            self.asked: Counter = Counter()

        def generate(self, model, prompt, **kwargs):
            piece = prompt.rsplit(TEXT_MARKER, 1)[-1]
            self.asked[piece] += 1
            if BREAK_MARKER not in prompt and self.asked[piece] <= 2:
                return "这段讲索引。"
            return super().generate(model, prompt, **kwargs)

    client = Hurried()
    try:
        installed = client.models()
    except OllamaDown:
        pytest.fail("Ollama is not running. Start Ollama, then run this test again.")
    model = DEFAULT_PROOFREAD_MODEL
    if model not in installed:
        pytest.fail(f"Model {model} is missing. Run: ollama pull {model}")
    checkpoint = tmp_path / "c.json"
    OllamaProofreader(client, chunk_chars=120).proofread("\n".join(lines), model, checkpoint, lambda d, t: None)
    client.unload(model)
    entries = [saved(checkpoint)["chunks"][str(i)] for i in range(3)]
    for line, entry in zip(lines, entries, strict=True):
        if entry["ok"]:
            assert same_content(line, entry["text"])
            assert any(mark in entry["text"] for mark in "，。")
        else:
            assert entry["text"] == line
    assert any(entry["ok"] for entry in entries), "the punctuation-only request never worked with the real model"
