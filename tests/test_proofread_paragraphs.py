"""Text the model could not proofread still takes part in paragraphing, and no paragraph is a wall of text (PRD line 50).

Everything goes through the real client and the real proofreader; only the Ollama service is faked,
because a real model's answers cannot be made repeatable. The paragraph limit is 350 plus a tolerance
of 10, written out as 360 here on purpose: a test that imported the number would follow a change of it.
"""

from __future__ import annotations

import json
import random
import re

import pytest

from coursescribe.pipeline import ProofreadBlocked
from coursescribe.proofread import BREAK_MARKER, apply_breaks, hard_split
from coursescribe.text import content_chars, split_sentences
from fake_ollama import Reply
from test_proofread_split import (  # noqa: F401  (service is a fixture)
    BAD708,
    CUT,
    GOOD100,
    LOST,
    TEXT,
    assert_blocked_with,
    bad_range,
    break_prompts,
    chunk_of,
    echo,
    faulty,
    polish_prompts,
    reader,
    run,
    saved,
    service,
    uniq,
)

LIMIT = 360


def _ascii(ch: str) -> bool:
    return ch.isascii() and ch.isalnum()


def _no_ascii_word_cut(paragraphs: list[str]) -> bool:
    return not any(_ascii(a[-1]) and _ascii(b[0]) for a, b in zip(paragraphs, paragraphs[1:]))


def _paragraphs(markdown: str) -> list[str]:
    return markdown.strip().split("\n\n") if markdown.strip() else []


def _failed_pieces(state: dict) -> int:
    return sum(
        not piece["ok"] for entry in state["chunks"].values() for piece in (entry.get("parts") or [entry])
    )


def _middle_lost(breaks: str = "1"):
    """THREE (three chunks of 100): the chunk of 乙 is always rejected, the rest are echoed; ``breaks`` is the break reply."""

    def respond(prompt):
        if BREAK_MARKER in prompt:
            return breaks
        chunk = chunk_of(prompt)
        return LOST if chunk[0] == "乙" else chunk + "。"

    return respond


THREE = "甲" * 89 + "\n" + "乙" * 89 + "\n" + "丙" * 89 + "\n"
THREE_MARKDOWN = "甲" * 89 + "。" + "\n\n" + "乙" * 89 + "丙" * 89 + "。\n"


# --- hard_split: one very long sentence cut into balanced parts ---


class TestHardSplit:
    @pytest.mark.parametrize(("size", "parts"), [(1, 1), (350, 1), (360, 1), (361, 2), (720, 2), (721, 3), (1000, 3)])
    def test_a_sentence_up_to_360_stays_whole_and_longer_ones_are_cut_evenly(self, size, parts):
        sentence = uniq(size)
        result = hard_split(sentence, LIMIT)
        assert len(result) == parts
        assert "".join(result) == sentence
        assert max(len(p) for p in result) - min(len(p) for p in result) <= 1

    def test_361_characters_give_two_nearly_equal_parts(self):
        a, b = hard_split(uniq(361), LIMIT)
        assert (len(a), len(b)) == (180, 181)

    def test_an_english_word_is_never_cut(self):
        sentence = "甲" * 340 + "Kubernetes" + "乙" * 350
        result = hard_split(sentence, LIMIT)
        assert "".join(result) == sentence
        assert max(len(p) for p in result) <= LIMIT
        assert _no_ascii_word_cut(result)
        assert any("Kubernetes" in p for p in result)

    def test_a_run_of_letters_longer_than_the_limit_is_the_one_thing_left_whole(self):
        assert hard_split("a" * 600, LIMIT) == ["a" * 600]

    def test_an_unsplittable_run_in_the_middle_still_lets_the_rest_be_cut(self):
        sentence = uniq(200) + "a" * 500 + uniq(200, 200)
        result = hard_split(sentence, LIMIT)
        assert "".join(result) == sentence
        assert any(p == "a" * 500 or p.count("a") == 500 for p in result)
        assert all(len(p) <= LIMIT or set(p) <= set("a") or p.count("a") == 500 for p in result)

    def test_empty(self):
        assert hard_split("", LIMIT) == [""]

    def test_pure_chinese_property(self):
        for size in range(361, 2001, 7):
            result = hard_split(uniq(size), LIMIT)
            assert "".join(result) == uniq(size)
            assert len(result) == -(-size // LIMIT)
            assert max(map(len, result)) <= LIMIT
            assert max(map(len, result)) - min(map(len, result)) <= 1
            assert min(map(len, result)) >= min(40, size / 2)

    def test_mixed_text_property(self):
        rng = random.Random(20261128)
        for _ in range(200):
            pieces: list[str] = []
            while sum(map(len, pieces)) < rng.randint(1, 2000):
                if rng.random() < 0.25:
                    pieces.append("".join(rng.choice("abcXYZ0189") for _ in range(rng.randint(1, 12))))
                else:
                    pieces.append(uniq(rng.randint(1, 30), rng.randint(0, 500)))
            sentence = "".join(pieces)
            result = hard_split(sentence, LIMIT)
            assert "".join(result) == sentence
            assert max(map(len, result)) <= LIMIT
            assert _no_ascii_word_cut(result)
            assert hard_split(sentence, LIMIT) == result  # the same every time
            if len(result) > 1:
                assert min(map(len, result)) >= min(40, len(sentence) / 2) - 12


class TestApplyBreaksWithLongSentences:
    LONG = uniq(708)
    SENTENCES = ["甲" * 50 + "。", LONG, "丙" * 100 + "。"]

    def test_by_default_a_long_sentence_stays_whole_as_before(self):
        assert apply_breaks(self.SENTENCES[1:2], [], min_chars=40, max_chars=350) == self.LONG

    def test_a_long_sentence_is_cut_after_the_break_positions_are_applied(self):
        result = apply_breaks(self.SENTENCES, [2], min_chars=40, max_chars=350, split_long_sentences=True)
        paragraphs = result.split("\n\n")
        assert "".join(paragraphs) == "".join(self.SENTENCES)
        assert all(len(p) <= LIMIT for p in paragraphs)
        # break 2 means "after the second sentence" even though that sentence was cut into parts
        assert paragraphs[-1] == self.SENTENCES[2]
        assert "".join(paragraphs[:-1]) == self.SENTENCES[0] + self.LONG

    def test_break_one_still_ends_the_first_sentence(self):
        result = apply_breaks(self.SENTENCES, [1], min_chars=40, max_chars=350, split_long_sentences=True)
        paragraphs = result.split("\n\n")
        assert paragraphs[0] == self.SENTENCES[0]
        assert "".join(paragraphs) == "".join(self.SENTENCES)
        assert all(len(p) <= LIMIT for p in paragraphs)

    def test_paragraphs_never_pass_the_limit_whatever_the_sentences(self):
        rng = random.Random(7)
        for _ in range(300):
            sentences = [uniq(rng.randint(1, 900), rng.randint(0, 100)) + "。" for _ in range(rng.randint(1, 8))]
            breaks = [rng.randint(1, 8) for _ in range(rng.randint(0, 4))]
            result = apply_breaks(sentences, breaks, min_chars=40, max_chars=350, split_long_sentences=True)
            paragraphs = result.split("\n\n")
            assert "".join(paragraphs) == "".join(sentences)
            assert max(map(len, paragraphs)) <= LIMIT


# --- through proofread() ---


class TestFailedTextTakesPartInParagraphs:
    def test_a_failed_chunk_joins_the_run_instead_of_standing_alone(self, service, tmp_path):
        fake = service(_middle_lost("1"))
        result = run(reader(fake, chunk_chars=100), THREE, tmp_path / "c.json")
        assert result.markdown == THREE_MARKDOWN
        assert (result.unproofread_chunks, result.total_chunks) == (1, 3)
        assert len(break_prompts(fake)) == 1
        assert "乙" * 89 in break_prompts(fake)[0]

    def test_a_708_character_unpunctuated_failed_chunk_gives_bounded_paragraphs(self, service, tmp_path):
        fake = service(bad_range)
        result = run(reader(fake), TEXT, tmp_path / "c.json")
        paragraphs = _paragraphs(result.markdown)
        assert paragraphs[0] == GOOD100 + "。"
        assert "".join(paragraphs[1:]) == BAD708
        assert len(paragraphs) - 1 >= 2
        assert all(40 <= len(p) <= LIMIT for p in paragraphs)
        assert (result.unproofread_chunks, result.total_chunks) == (8, 2)

    def test_a_good_run_without_failures_is_paragraphed_as_before(self, service, tmp_path):
        fake = service(lambda p: "1" if BREAK_MARKER in p else chunk_of(p) + "。")
        result = run(reader(fake, chunk_chars=100), THREE, tmp_path / "c.json")
        assert result.markdown == "甲" * 89 + "。\n\n" + "乙" * 89 + "。" + "丙" * 89 + "。\n"

    @pytest.mark.parametrize("failed", ["甲", "乙", "丙"], ids=["start", "middle", "end"])
    def test_a_failed_chunk_anywhere_keeps_the_order_and_every_character(self, service, tmp_path, failed):
        def respond(prompt):
            if BREAK_MARKER in prompt:
                return "无"
            chunk = chunk_of(prompt)
            return LOST if chunk[0] == failed else chunk + "。"

        fake = service(respond)
        result = run(reader(fake, chunk_chars=100), THREE, tmp_path / "c.json")
        assert content_chars(result.markdown) == content_chars(THREE)
        assert result.markdown.replace("\n", "").replace("。", "") == THREE.replace("\n", "")
        assert (result.unproofread_chunks, result.total_chunks) == (1, 3)

    def test_a_very_short_failed_chunk_does_not_make_a_short_paragraph(self, service, tmp_path):
        text = uniq(89, 100) + "\n" + "乙" * 10 + "\n" + uniq(89, 300) + "\n"

        def respond(prompt):
            if BREAK_MARKER in prompt:
                return "1,2"
            chunk = chunk_of(prompt)
            return LOST if chunk[0] == "乙" else chunk + "。"

        fake = service(respond)
        result = run(reader(fake, chunk_chars=100), text, tmp_path / "c.json")
        paragraphs = _paragraphs(result.markdown)
        assert content_chars("".join(paragraphs)) == content_chars(text)
        assert all(len(p) >= 40 for p in paragraphs)

    def test_a_long_sentence_the_model_accepted_is_bounded_too(self, service, tmp_path):
        text = uniq(500)
        fake = service(echo)
        result = run(reader(fake), text, tmp_path / "c.json")
        paragraphs = _paragraphs(result.markdown)
        assert len(paragraphs) >= 2
        assert all(len(p) <= LIMIT for p in paragraphs)
        assert "".join(paragraphs) == text + "。"

    def test_progress_still_counts_chunks_not_pieces(self, service, tmp_path):
        seen = []
        run(reader(service(bad_range)), TEXT, tmp_path / "c.json", seen)
        assert seen == [(1, 2), (2, 2)]

    def test_nothing_proofread_at_all_still_blocks_and_keeps_no_checkpoint(self, service, tmp_path):
        checkpoint = tmp_path / "c.json"
        with pytest.raises(ProofreadBlocked, match="一段都没有成功"):
            run(reader(service(bad_range)), BAD708, checkpoint)
        assert not checkpoint.exists()

    def test_one_rescued_piece_among_failed_ones_is_not_a_total_failure(self, service, tmp_path):
        rescued = {"done": False}

        def respond(prompt):
            if BREAK_MARKER in prompt:
                return "无"
            chunk = chunk_of(prompt)
            if len(chunk) <= 150 and not rescued["done"] and chunk[0] == BAD708[0]:
                rescued["done"] = True
                return chunk + "。"
            return LOST

        fake = service(respond)
        result = run(reader(fake), BAD708, tmp_path / "c.json")
        assert (result.unproofread_chunks, result.total_chunks) == (7, 1)
        assert content_chars(result.markdown) == content_chars(BAD708)


def _bad_only(breaks: str):
    """Only the text of BAD708 is rejected (every piece of it); everything else is echoed."""

    def respond(prompt):
        if BREAK_MARKER in prompt:
            return breaks
        chunk = chunk_of(prompt)
        return LOST if 0x4E00 <= ord(chunk[0]) < 0x4E00 + 708 else chunk + "。"

    return respond


class TestBreakNumbersAreNotShifted:
    GOOD2 = uniq(60, 1100) + "。" + uniq(60, 1200) + "。"

    def _text(self):
        return GOOD100 + "\n" + BAD708 + "\n" + self.GOOD2

    def test_a_cut_inside_a_failed_block_does_not_renumber_the_sentences(self, service, tmp_path):
        # break 2 is after the sentence made of the failed text and the first good sentence
        fake = service(_bad_only("2"))
        result = run(reader(fake), self._text(), tmp_path / "c.json")
        prompt = break_prompts(fake)[0]
        assert "2. " + BAD708 in prompt  # the failed block is one numbered line, not cut before numbering
        assert "3. " in prompt
        paragraphs = _paragraphs(result.markdown)
        assert content_chars("".join(paragraphs)) == content_chars(self._text())
        assert all(len(p) <= LIMIT for p in paragraphs)
        assert paragraphs[-1].startswith(uniq(60, 1200)[0])  # the break fell exactly before the last sentence
        assert paragraphs[-2].endswith("。")

    def test_the_stored_breaks_give_the_same_paragraphs_on_a_second_run(self, service, tmp_path):
        checkpoint = tmp_path / "c.json"
        first = run(reader(service(_bad_only("2"))), self._text(), checkpoint)
        fake = service(_bad_only("1"))
        second = run(reader(fake), self._text(), checkpoint)
        assert second.markdown == first.markdown
        assert fake.prompts == []


class TestParagraphingIsInvariantOverRandomDocuments:
    def test_content_order_bound_and_count_hold_whatever_fails(self, service, tmp_path):
        rng = random.Random(20261129)
        blocked = 0
        for number in range(30):
            lines = []
            for _ in range(rng.randint(1, 5)):
                parts: list[str] = []
                target = rng.randint(10, 450)
                while sum(map(len, parts)) < target:
                    if rng.random() < 0.2:
                        parts.append(" " + rng.choice(["Kubernetes", "git", "API", "x1y2"]) + " ")
                    else:
                        parts.append(uniq(rng.randint(3, 40), rng.randint(0, 1400)))  # below every filler character
                lines.append("".join(parts).strip())
            text = "\n".join(lines) + "\n"
            fail_if = rng.choice([0, 1, 2])
            breaks_rng = random.Random(number)

            def respond(prompt, fail_if=fail_if, breaks_rng=breaks_rng):
                if BREAK_MARKER in prompt:
                    return ",".join(str(breaks_rng.randint(0, 9)) for _ in range(breaks_rng.randint(0, 4))) or "无"
                chunk = chunk_of(prompt)
                return LOST if sum(map(ord, chunk)) % 3 == fail_if else chunk + "。"

            fake = service(respond)
            checkpoint = tmp_path / f"c{number}.json"
            try:
                result = run(reader(fake, chunk_chars=500), text, checkpoint)
            except ProofreadBlocked as exc:
                assert "一段都没有成功" in str(exc)
                blocked += 1
                continue
            paragraphs = _paragraphs(result.markdown)
            assert content_chars("".join(paragraphs)) == content_chars(text)
            assert all(len(p) <= LIMIT for p in paragraphs)
            words = [w.lower() for w in re.findall(r"[A-Za-z0-9]+", text)]
            assert [w.lower() for p in paragraphs for w in re.findall(r"[A-Za-z0-9]+", p)] == words  # none cut in two
            assert result.unproofread_chunks == _failed_pieces(saved(checkpoint))
            assert result.total_chunks == len(saved(checkpoint)["chunks"])
        assert blocked < 30


class TestServiceErrorsAtTheParagraphRequest:
    BREAK_REQUEST = 40  # the good chunk (1), the failed one (38) and then the one request for paragraphs

    @pytest.mark.parametrize("kind", ["down", "missing", "timeout", "busy"])
    def test_a_service_error_waits_keeps_the_chunks_and_resumes_asking_only_for_paragraphs(
        self, service, tmp_path, kind
    ):
        baseline = run(reader(service(bad_range)), TEXT, tmp_path / "base.json")
        respond, client = faulty(bad_range, kind, self.BREAK_REQUEST)
        checkpoint = tmp_path / "c.json"
        with pytest.raises(ProofreadBlocked) as exc:
            run(reader(service(respond), client, timeout=0.5), TEXT, checkpoint)
        assert_blocked_with(kind, exc)
        state = saved(checkpoint)
        assert set(state["chunks"]) == {"0", "1"}
        assert state["breaks"] == {}
        fake = service(bad_range)
        resumed = run(reader(fake), TEXT, checkpoint)
        assert polish_prompts(fake) == []
        assert len(break_prompts(fake)) == 1
        assert resumed == baseline

    @pytest.mark.parametrize("bad", [Reply("x", status=400), Reply("1", fields=CUT)], ids=["bad-request", "cut-off"])
    def test_a_plain_error_leaves_the_part_unbroken_but_still_bounded(self, service, tmp_path, bad):
        def respond(prompt):
            return bad if BREAK_MARKER in prompt else bad_range(prompt)

        checkpoint = tmp_path / "c.json"
        result = run(reader(service(respond)), TEXT, checkpoint)
        assert saved(checkpoint)["breaks"] == {"0/0": []}
        paragraphs = _paragraphs(result.markdown)
        assert content_chars("".join(paragraphs)) == content_chars(TEXT)
        assert all(len(p) <= LIMIT for p in paragraphs)
        assert len(paragraphs) >= 3


class TestInterruptedAndRepeatedRuns:
    @pytest.mark.parametrize("at", [1, 2, 3, 20, 39, 40])
    def test_an_interruption_anywhere_gives_the_same_result_after_resuming(self, service, tmp_path, at):
        base = tmp_path / "base.json"
        baseline = run(reader(service(bad_range)), TEXT, base)
        respond, client = faulty(bad_range, "down", at)
        checkpoint = tmp_path / "c.json"
        with pytest.raises(ProofreadBlocked):
            run(reader(service(respond), client), TEXT, checkpoint)
        fake = service(bad_range)
        resumed = run(reader(fake), TEXT, checkpoint)
        assert resumed == baseline
        assert saved(checkpoint)["chunks"] == saved(base)["chunks"]
        assert saved(checkpoint)["breaks"] == saved(base)["breaks"]
        if at >= 2:
            assert not any(chunk_of(p)[0] == GOOD100[0] for p in polish_prompts(fake))

    def test_repeating_a_finished_run_asks_nothing_and_changes_nothing(self, service, tmp_path):
        checkpoint = tmp_path / "c.json"
        first = run(reader(service(bad_range)), TEXT, checkpoint)
        before = checkpoint.read_bytes()
        fake = service(bad_range)
        second = run(reader(fake), TEXT, checkpoint)
        assert second == first
        assert fake.prompts == []
        assert checkpoint.read_bytes() == before


class TestOldCheckpoints:
    def _old_state(self, service, tmp_path, breaks: dict, failed_middle: bool):
        checkpoint = tmp_path / "c.json"
        run(reader(service(lambda p: "1" if BREAK_MARKER in p else chunk_of(p) + "。"), chunk_chars=100), THREE, checkpoint)
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        if failed_middle:
            state["chunks"]["1"] = {"text": "乙" * 89, "ok": False}
        state["breaks"] = breaks
        state.pop("v", None)
        checkpoint.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        return checkpoint

    def test_old_breaks_numbered_around_a_failed_chunk_are_asked_again(self, service, tmp_path):
        checkpoint = self._old_state(service, tmp_path, {"0/0": [], "1/0": []}, failed_middle=True)
        fake = service(_middle_lost("1"))
        result = run(reader(fake, chunk_chars=100), THREE, checkpoint)
        assert polish_prompts(fake) == []  # an old failed entry is final, not retried
        assert len(break_prompts(fake)) == 1
        assert "乙" * 89 in break_prompts(fake)[0]
        assert result.markdown == THREE_MARKDOWN
        assert (result.unproofread_chunks, result.total_chunks) == (1, 3)
        assert "v" in saved(checkpoint)

    def test_old_breaks_without_a_failed_chunk_are_kept(self, service, tmp_path):
        checkpoint = self._old_state(service, tmp_path, {"0/0": [1]}, failed_middle=False)
        fake = service(lambda p: "2" if BREAK_MARKER in p else chunk_of(p) + "。")
        result = run(reader(fake, chunk_chars=100), THREE, checkpoint)
        assert fake.prompts == []
        assert result.markdown == "甲" * 89 + "。\n\n" + "乙" * 89 + "。" + "丙" * 89 + "。\n"

    def test_breaks_stored_by_the_new_version_are_kept(self, service, tmp_path):
        checkpoint = tmp_path / "c.json"
        first = run(reader(service(_middle_lost("1")), chunk_chars=100), THREE, checkpoint)
        fake = service(_middle_lost("2"))
        second = run(reader(fake, chunk_chars=100), THREE, checkpoint)
        assert fake.prompts == []
        assert second == first


def test_the_sentences_the_break_prompt_numbers_are_the_ones_the_breaks_apply_to():
    text = "甲" * 50 + "。" + uniq(708) + "。" + "丙" * 60 + "。"
    sentences = split_sentences(text)
    paragraphs = apply_breaks(sentences, [2], 40, 350, split_long_sentences=True).split("\n\n")
    assert paragraphs[-1] == sentences[2]
