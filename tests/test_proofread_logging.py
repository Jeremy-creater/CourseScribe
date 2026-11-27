"""The log says which chunk failed and how it was rescued, and never repeats lecture text (WI-4).

Everything goes through the real client and the real proofreader; only the Ollama service is faked.
"""

from __future__ import annotations

import logging
import random
import re
from collections import Counter

import pytest

from coursescribe.pipeline import ProofreadBlocked
from fake_ollama import Reply
from test_proofread_rescue import GOOD100, LOST, TEXT, P, TWO_CHUNKS, punct, run_chunks, scripted  # noqa: F401
from test_proofread_split import (  # noqa: F401  (service is a fixture)
    BREAK_MARKER,
    bad_range,
    chunk_of,
    echo,
    faulty,
    reader,
    reject_above,
    run,
    saved,
    service,
    uniq,
)

LOGGER = "coursescribe.proofread"
MARKER = re.compile(r"chunk (\d+)/(\d+)")


@pytest.fixture
def logs(caplog):
    with caplog.at_level(logging.INFO, logger=LOGGER):
        yield caplog


def chunk_records(caplog):
    return [r for r in caplog.records if MARKER.search(r.getMessage())]


def warnings_in(caplog):
    return [r for r in caplog.records if r.levelno >= logging.WARNING]


def at(caplog, level):
    return [r for r in chunk_records(caplog) if r.levelno == level]


def three_chunks():
    return "\n".join(uniq(100, 1000 * i) for i in range(3))


def only_chunk_starting_with(first, bad):
    def respond(prompt):
        if BREAK_MARKER in prompt:
            return "无"
        chunk = chunk_of(prompt)
        return bad(chunk) if chunk[0] == first else chunk + "。"

    return respond


class TestOutcomes:
    def test_a_chunk_recovered_by_splitting_is_an_info_line(self, service, tmp_path, logs):
        run_chunks(service, tmp_path, reject_above(400), text=TEXT, chunk_chars=800)
        records = chunk_records(logs)
        assert len(records) == 1
        assert records[0].levelno == logging.INFO
        assert "chunk 2/2" in records[0].getMessage() and "split" in records[0].getMessage()
        assert not [r for r in warnings_in(logs) if MARKER.search(r.getMessage())]
        # the existing warning for each rejected whole attempt is still there
        assert sum("changed the content; rejected" in r.getMessage() for r in logs.records) == 2

    def test_a_piece_rescued_by_the_punctuation_request_is_an_info_line(self, service, tmp_path, logs):
        run_chunks(service, tmp_path, scripted(LOST, LOST, punct(P)))
        records = chunk_records(logs)
        assert len(records) == 1
        assert records[0].levelno == logging.INFO
        assert "chunk 2/2" in records[0].getMessage() and "rescue" in records[0].getMessage()
        assert not [r for r in warnings_in(logs) if MARKER.search(r.getMessage())]

    def test_a_total_failure_is_a_warning_naming_chunk_and_piece(self, service, tmp_path, logs):
        _, checkpoint, result = run_chunks(service, tmp_path, bad_range, text=TEXT, chunk_chars=800)
        pieces = len(saved(checkpoint)["chunks"]["1"]["parts"])
        assert pieces > 1 and result.unproofread_chunks == pieces
        failed = [r for r in warnings_in(logs) if "chunk 2/2" in r.getMessage()]
        assert len(failed) == pieces
        for number, record in enumerate(failed, start=1):
            assert f"piece {number}/{pieces}" in record.getMessage()

    def test_a_normal_run_logs_no_warning_and_no_chunk_line(self, service, tmp_path, logs):
        run_chunks(service, tmp_path, echo, text=three_chunks() + "\n" + three_chunks(), chunk_chars=150)
        assert warnings_in(logs) == []
        assert chunk_records(logs) == []

    @pytest.mark.parametrize("index", [0, 1, 2])
    def test_the_chunk_number_counts_from_one(self, service, tmp_path, logs, index):
        text = three_chunks()
        first = text.split("\n")[index][0]
        run_chunks(service, tmp_path, only_chunk_starting_with(first, lambda c: LOST), text=text, chunk_chars=150)
        failed = [r.getMessage() for r in warnings_in(logs) if MARKER.search(r.getMessage())]
        assert len(failed) == 1
        assert f"chunk {index + 1}/3" in failed[0]
        assert "chunk 0/" not in logs.text

    def test_the_levels_in_a_mixed_chunk(self, service, tmp_path, logs):
        quarters = [uniq(100, 300 * i) for i in range(4)]
        bad = "".join(quarters)
        seen: Counter = Counter()

        def respond(prompt):
            if BREAK_MARKER in prompt:
                return "无"
            chunk = chunk_of(prompt)
            if chunk[0] == GOOD100[0]:
                return chunk + "。"
            if len(chunk) > 150 or chunk == quarters[2]:
                return LOST
            if chunk == quarters[1]:
                seen[chunk] += 1
                return LOST if seen[chunk] < 3 else punct(chunk)
            return chunk + "。"

        run_chunks(service, tmp_path, respond, text=GOOD100 + "\n" + bad, chunk_chars=450)
        failed = [r for r in warnings_in(logs) if MARKER.search(r.getMessage())]
        assert len(failed) == 1 and "chunk 2/2" in failed[0].getMessage() and "piece 3/4" in failed[0].getMessage()
        infos = at(logs, logging.INFO)
        assert sum("split" in r.getMessage() for r in infos) == 1
        rescued = [r.getMessage() for r in infos if "rescue" in r.getMessage()]
        assert len(rescued) == 1 and "piece 2/4" in rescued[0]


class TestExistingWarningsAndErrors:
    def test_every_rejected_reply_still_has_its_own_warning(self, service, tmp_path, logs):
        fake, _, _ = run_chunks(service, tmp_path, bad_range, text=TEXT, chunk_chars=800)
        asked = [p for p in fake.prompts if BREAK_MARKER not in p and chunk_of(p)[0] != GOOD100[0]]
        assert sum("changed the content; rejected" in r.getMessage() for r in logs.records) == len(asked)

    @pytest.mark.parametrize("kind", ["down", "missing", "timeout", "busy"])
    def test_a_service_error_logs_no_failed_chunk_line(self, service, tmp_path, logs, kind):
        respond, client = faulty(reject_above(400), kind, 4)
        fake = service(respond)
        with pytest.raises(ProofreadBlocked):
            run(reader(fake, client_class=client, timeout=0.5), TEXT, tmp_path / "c.json")
        assert chunk_records(logs) == []


class TestRerunsAndResumes:
    def test_a_rerun_from_a_finished_checkpoint_logs_nothing_about_chunks(self, service, tmp_path, logs):
        fake, checkpoint, _ = run_chunks(service, tmp_path, bad_range, text=TEXT, chunk_chars=800)
        assert chunk_records(logs)
        logs.clear()
        before = len(fake.prompts)
        run(reader(fake, chunk_chars=800), TEXT, checkpoint)
        assert [p for p in fake.prompts[before:] if BREAK_MARKER not in p] == []
        assert chunk_records(logs) == []
        assert not [r for r in logs.records if "split" in r.getMessage() or "rescue" in r.getMessage()]
        assert warnings_in(logs) == []

    def test_a_resume_logs_only_the_work_of_the_resumed_run(self, service, tmp_path, logs):
        respond, client = faulty(reject_above(400), "down", 5)
        first = service(respond)
        checkpoint = tmp_path / "c.json"
        with pytest.raises(ProofreadBlocked):
            run(reader(first, client_class=client, chunk_chars=800), TEXT, checkpoint)
        assert set(saved(checkpoint)["chunks"]) == {"0"}
        logs.clear()
        run(reader(service(reject_above(400)), chunk_chars=800), TEXT, checkpoint)
        records = chunk_records(logs)
        assert records and all("chunk 2/2" in r.getMessage() for r in records)


class TestNoLectureText:
    @pytest.mark.parametrize(
        "flow",
        ["split", "rescue", "failed", "rescue-refused-with-formatting"],
    )
    def test_no_character_of_the_source_or_a_reply_is_logged(self, service, tmp_path, logs, flow):
        if flow == "split":
            run_chunks(service, tmp_path, reject_above(400), text=TEXT, chunk_chars=800)
            seen = set(TEXT) | set(LOST.text if hasattr(LOST, "text") else "这段讲索引。")
        elif flow == "rescue":
            run_chunks(service, tmp_path, scripted(LOST, LOST, punct(P)))
            seen = set(TWO_CHUNKS) | set(punct(P)) | set("这段讲索引。")
        elif flow == "failed":
            run_chunks(service, tmp_path, bad_range, text=TEXT, chunk_chars=800)
            seen = set(TEXT) | set("这段讲索引。")
        else:
            run_chunks(service, tmp_path, scripted(LOST, LOST, lambda c: "**" + punct(c)))
            seen = set(TWO_CHUNKS) | set(punct(P)) | set("这段讲索引。*")
        assert chunk_records(logs)
        assert set(logs.text) & (seen - set("*\n")) == set()
        assert "**" not in logs.text

    @pytest.mark.parametrize("seed", range(10))
    def test_property_random_flows_log_valid_numbers_and_no_text(self, service, tmp_path, logs, seed):
        rng = random.Random(seed)
        text = GOOD100 + "\n" + uniq(rng.randint(151, 450), 50)
        seen: Counter = Counter()

        def respond(prompt):
            if BREAK_MARKER in prompt:
                return "无"
            chunk = chunk_of(prompt)
            if chunk[0] == GOOD100[0]:
                return chunk + "。"
            mode = random.Random(f"{seed}:{chunk}").choice(["ok", "lost", "punct"])
            seen[chunk] += 1
            if mode == "ok":
                return chunk + "。"
            if mode == "punct" and seen[chunk] >= 3:
                return punct(chunk)
            return LOST

        _, _, result = run_chunks(service, tmp_path, respond, text=text, chunk_chars=150)
        for record in chunk_records(logs):
            number, total = map(int, MARKER.search(record.getMessage()).groups())
            assert 1 <= number <= total == result.total_chunks
        assert set(logs.text) & ((set(text) | set("这段讲索引。")) - {"\n"}) == set()
