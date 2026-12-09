"""Proofreading: fix the words without ever losing them.

Order: read the word list once -> remove tics and fillers -> cut into chunks and join
each chunk's lines -> apply the word list, then the built-in English spelling ->
proofread chunk by chunk, checking each reply for lost text -> remove fillers again,
now that punctuation shows where clauses end, and change back only the fixes the
model undid -> ask only for paragraph positions, so the model never touches the
body text while paragraphing.
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
import unicodedata
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TypeVar

from coursescribe.files import atomic_write_json, read_json
from coursescribe.ollama import (
    OllamaBusy,
    OllamaClient,
    OllamaDown,
    OllamaError,
    OllamaModelMissing,
    OllamaTimeout,
)
from coursescribe.pipeline import ProofreadBlocked, ProofreadResult
from coursescribe.text import _term_spans, chunk_text, clean_fillers, clean_tics, content_chars, correct_terms, split_sentences
from coursescribe.vocabulary import EMPTY, Vocabulary, _fix_spans, fix_reply

logger = logging.getLogger(__name__)

TEXT_MARKER = "\n---\n"
BREAK_MARKER = "只返回句子编号"

_CHUNK_CHARS = 800  # small enough to redo quickly, and well inside the model's context
_ATTEMPTS = 2
_MIN_SPLIT_CHARS = 150  # a piece of this size or less is not cut further
_MIN_PARAGRAPH_CHARS = 40
_MAX_PARAGRAPH_CHARS = 350  # longer reads as a wall of text
_PARAGRAPH_TOLERANCE = 10  # a sentence or paragraph up to 360 characters is left whole
_STATE_VERSION = 2  # 1 (no "v" in the file): a failed chunk stood alone, so paragraph runs were numbered around it
_BREAK_WINDOW_CHARS = 3000

_FILLERS = frozenset("嗯呃啊呢哦额唉哎呀嘛哈")
# Tics the clean copy may drop (PRD), as compared: letters and digits only, lower case.
_TIC_WORDS = ("对不对", "对吧", "对啊", "是吧", "yeah", "这个", "那个", "然后")
_MAX_LOST_RUN = 2  # characters: a longer gap is lost or invented text
_MAX_STUTTER = 6  # a doubled run longer than this is a repeated passage, not a stutter
_RESTATE_WIDTHS = (2, 3, 4)  # a phrase said twice, the second time with one character misheard
_MAX_SPELLING_FIX = 4  # letters an English respelling may drop or add
_MAX_REPLACED = 6
_MAX_TERM_LENGTH = 12
_MAX_CHANGED_RATIO = 0.05
_MIN_CHANGES_ALLOWED = 3
_MIN_SEARCH_WIDTH = 40
_SEARCH_WIDTH_RATIO = 0.1
_FORMATTING = ("#", "*", "`", ">", "- ")
# Errors of the service rather than of this piece of text: proofreading waits instead.
_NOT_THIS_CHUNK = (OllamaDown, OllamaModelMissing, OllamaTimeout, OllamaBusy)

T = TypeVar("T")

_PROMPT = (
    "你是中文讲课转录稿的编辑。把下面的口语转录整理成可直接阅读的文字稿，要求：\n"
    "1. 按语义加标点（逗号、句号、问号等）并断句；\n"
    "2. 修正错别字和同音识别错误，拿不准就保持原样；英文术语保持英文原文，不要翻译；\n"
    "3. 删除口头禅和无意义的词：嗯、呃、啊、呢、哈、呀、对吧、对不对、对啊、yeah，"
    "以及作停顿用的“这个”“那个”“然后呢”；口吃式的紧挨着重复只保留一遍；\n"
    "4. 指代 AI、软件、工具、模型时用“它”，不用“他”；\n"
    "5. 除以上几点，逐字保留原文的每一句话和说话顺序，不得总结、概括、改写、合并或增加任何内容。\n"
    "不要加标题、列表或任何格式。直接返回处理后的正文，不要任何说明或前缀。"
)
_PUNCT_PROMPT = (
    "下面是一段没有标点的讲课转录稿。你只做一件事：加标点符号（逗号、句号、问号等）并断句。\n"
    "不改、不增、不删、不换任何一个字，不翻译，英文单词、数字和大小写都保持原样；"
    "不要加标题、列表或任何格式。直接返回加了标点的正文，不要任何说明或前缀。"
)
_TERMS_NOTE = "\n本课的常用词：{terms}。转录里读音相同或相近的错字，改成这些词。"
TIMEOUT_MESSAGE = (
    "校对服务（Ollama）太久没有回应，可能正忙，或显卡内存（显存）不够跑得很慢。文字稿已保存，已校对好的段落也会保留。"
    "请稍后点“继续校对”，会从没做完的段落接着做；一直这样的话，请关掉其他占用显卡的程序，或在设置里换一个小一点的模型。"
)
BUSY_MESSAGE = (
    "校对服务（Ollama）暂时出错了，可能是显卡内存（显存）不够或服务不稳定。文字稿已保存，已校对好的段落也会保留。"
    "请稍后点“继续校对”，会从没做完的段落接着做；一直这样的话，请重启 Ollama"
    "（在屏幕右下角的托盘图标里退出 Ollama 再打开），或在设置里换一个小一点的模型。"
)
_RETRY_NOTE = "\n注意：上一次的结果漏掉或改动了原文内容。这一次除口头禅外必须一字不漏。"
_BREAK_PROMPT = (
    "下面是一段讲课转录稿，已经按句子编号，每行一句。请根据话题转换，判断应该在哪些句子之后分段。"
    "每段应包含完整的一层意思，通常 3 到 6 句、100 到 300 字，不要一两句话就分一段，也不要整页一段。\n"
    f"{BREAK_MARKER}，用逗号分隔，例如：3,8,15。不要返回任何正文或解释；如果不需要分段，返回“无”。\n\n"
)


def is_lossless(original: str, corrected: str) -> bool:
    """Whether ``corrected`` keeps the content of ``original``.

    Compares letters and digits only. Allows dropped fillers, fixed typos and a
    misheard term written in English. Rejects any gap, addition or rewrite
    beyond a couple of characters, and any formatting the source did not have.
    """
    if any(mark in corrected and mark not in original for mark in _FORMATTING):
        return False
    before = content_chars(original)
    after = content_chars(corrected)
    limit = max(_MIN_CHANGES_ALLOWED, len(before) * _MAX_CHANGED_RATIO)
    differences = _differences(before, after, max(_MIN_SEARCH_WIDTH, int(len(before) * _SEARCH_WIDTH_RATIO)))
    if differences is None:
        return False
    changed = 0
    for old, new in differences:
        if old and new:
            if (old.isascii() or new.isascii()) and max(len(old), len(new)) <= _MAX_TERM_LENGTH:
                changed += 1
            elif len(old) <= _MAX_REPLACED and abs(len(old) - len(new)) <= 1:
                changed += max(len(old), len(new))
            else:
                return False
        elif not new and len(old) <= _MAX_STUTTER and old * 2 in before:
            continue  # a stutter: the same words said twice in a row, kept once
        elif not new and _is_restated(old, before):
            continue  # "闭环了闭闺了": said again with a misheard character, kept once
        elif (old + new).isascii() and len(old + new) <= _MAX_SPELLING_FIX:
            changed += 1  # part of a misheard English word respelled, "client" -> "CLI"
        else:
            real = _without_tics("".join(ch for ch in old + new if ch not in _FILLERS))
            if len(real) > _MAX_LOST_RUN:
                return False
            changed += len(real)
    return changed <= limit


def same_content(original: str, reply: str) -> bool:
    """Whether ``reply`` has exactly the letters and digits of ``original``, as written.

    Only punctuation and spaces may differ. Stricter than ``is_lossless`` on purpose: no fixes, no
    dropped fillers, and no change of case or width (no NFKC, no case folding).
    """
    return _alphanumerics(original) == _alphanumerics(reply)


def _alphanumerics(text: str) -> str:
    return "".join(ch for ch in text if ch.isalnum())


def split_half(chunk: str, pauses: Iterable[int] | None = None) -> tuple[str, str] | None:
    """Cut ``chunk`` into two halves that join back to it exactly, or None if it cannot be cut.

    The cut is the pause in ``pauses`` nearest the middle that leaves both halves at least a
    quarter of the chunk (PRD). Without one, it is the position nearest the middle. Either way it
    never falls inside a run of ASCII letters and digits, so no English word or number is cut in
    two, and a tie goes to the earlier position.
    """
    size = len(chunk)
    legal = [
        at
        for at in range(1, size)
        if not (_is_word_char(chunk[at - 1]) and _is_word_char(chunk[at]))
    ]
    if not legal:
        return None
    usable = {
        at
        for at in (pauses or ())
        if 0 < at < size
        and not (_is_word_char(chunk[at - 1]) and _is_word_char(chunk[at]))
        and 4 * at >= size
        and 4 * (size - at) >= size
    }
    best = min(usable or legal, key=lambda at: (abs(2 * at - size), at))
    return chunk[:best], chunk[best:]


_PAUSE_MARKS = frozenset("，。？！；")
_ASCII_PAUSE_MARKS = frozenset(",?!;")  # a pause only when no English letter or digit follows: "1,000"


def fixed_with_pauses(raw_chunk: str, vocabulary: Vocabulary) -> tuple[str, list[int]]:
    """The text sent for one chunk, and the places in it where the speaker paused (PRD).

    A pause is a line break of the transcript, or the place right after a comma, full stop,
    question mark, exclamation mark or semicolon already in it. The positions follow the word
    list's fixes and then the built-in spelling; one that falls strictly inside a fixed word is
    dropped, and so is one that ends up inside an English word.
    """
    joined, line_ends = _join_lines_with_ends(raw_chunk)
    pauses = set(line_ends) | _mark_pauses(joined)
    fixed, spans = _fix_spans(joined, vocabulary)
    moved = _carry(pauses, spans)
    fixed, spans = _term_spans(fixed)
    moved = _carry(moved, spans)
    return fixed, sorted(
        {
            at
            for at in moved
            if 0 < at < len(fixed) and not (_is_word_char(fixed[at - 1]) and _is_word_char(fixed[at]))
        }
    )


def _mark_pauses(text: str) -> set[int]:
    return {
        index + 1
        for index, ch in enumerate(text)
        if ch in _PAUSE_MARKS
        or (ch in _ASCII_PAUSE_MARKS and (index + 1 == len(text) or not _is_word_char(text[index + 1])))
    }


def _carry(positions: Iterable[int], spans: list[tuple[int, int, int]]) -> list[int]:
    """Positions after replacing each (start, end, new length) span; one strictly inside a span is dropped.

    ``spans`` are sorted and do not overlap. A position at a span's start stays; one at its end
    moves with it.
    """
    carried: list[int] = []
    shift = 0
    index = 0
    for at in sorted(positions):
        while index < len(spans) and spans[index][1] <= at:
            start, end, written = spans[index]
            shift += written - (end - start)
            index += 1
        if index < len(spans) and spans[index][0] < at:
            continue
        carried.append(at + shift)
    return carried


def _is_word_char(ch: str) -> bool:
    return ch.isascii() and ch.isalnum()


def _is_restated(removed: str, text: str) -> bool:
    """Whether ``removed`` lies inside a phrase that ``text`` says twice in a row, one character apart."""
    if not removed:
        return False
    at = text.find(removed)
    while at != -1:
        for width in _RESTATE_WIDTHS:
            if len(removed) > 2 * width:
                continue
            for start in range(max(0, at + len(removed) - 2 * width), min(at, len(text) - 2 * width) + 1):
                first, second = text[start : start + width], text[start + width : start + 2 * width]
                if sum(x != y for x, y in zip(first, second)) <= 1:
                    return True
        at = text.find(removed, at + 1)
    return False


def _without_tics(run: str) -> str:
    previous = None
    while previous != run:
        previous = run
        for word in _TIC_WORDS:
            run = run.replace(word, "")
    return run


def _differences(before: str, after: str, width: int) -> list[tuple[str, str]] | None:
    """The smallest set of (old, new) edits, or None if it needs more than ``width``.

    A true edit-distance alignment: a quicker matcher pairs up the wrong copy when
    a teacher repeats a passage, and then reports intact text as lost. Only cells
    near the diagonal are computed, which keeps this fast and bounds the work.
    """
    if abs(len(before) - len(after)) > width:
        return None
    outside = width + 1
    # moves[i][j - low(i)]: 0 match, 1 substitute, 2 delete from before, 3 insert from after
    moves: list[list[int]] = []
    row = {j: j for j in range(0, min(width, len(after)) + 1)}
    for i, old_char in enumerate(before, start=1):
        low, high = max(0, i - width), min(len(after), i + width)
        current: dict[int, int] = {}
        chosen = []
        for j in range(low, high + 1):
            options = [(row.get(j, outside) + 1, 2), (current.get(j - 1, outside) + 1, 3)]
            if j > 0:
                same = old_char == after[j - 1]
                options.insert(0, (row.get(j - 1, outside) + (0 if same else 1), 0 if same else 1))
            else:
                options[0] = (i, 2)
            best, move = min(options, key=lambda option: option[0])
            current[j] = best
            chosen.append(move)
        if min(current.values(), default=outside) > width:
            return None
        moves.append(chosen)
        row = current
    if not before:
        return [("", after)] if after else []
    if row.get(len(after), outside) > width:
        return None

    edits: list[tuple[str, str]] = []
    old_run: list[str] = []
    new_run: list[str] = []
    i, j = len(before), len(after)
    while i > 0 or j > 0:
        move = 3 if i == 0 else moves[i - 1][j - max(0, i - width)]
        if move == 0:
            if old_run or new_run:
                edits.append(("".join(reversed(old_run)), "".join(reversed(new_run))))
                old_run, new_run = [], []
            i, j = i - 1, j - 1
            continue
        if move in (1, 2):
            old_run.append(before[i - 1])
            i -= 1
        if move in (1, 3):
            new_run.append(after[j - 1])
            j -= 1
    if old_run or new_run:
        edits.append(("".join(reversed(old_run)), "".join(reversed(new_run))))
    edits.reverse()
    return edits


_NUMBER = re.compile(r"[0-9]+(?:\.[0-9]+)*")
_MAX_DIGITS = 7


def parse_breaks(reply: str, sentence_count: int) -> list[int]:
    """Read paragraph positions from a reply; everything else in it is ignored."""
    text = unicodedata.normalize("NFKC", reply)
    found: set[int] = set()
    for match in _NUMBER.finditer(text):
        token = match.group()
        negative = match.start() > 0 and text[match.start() - 1] == "-"
        if "." in token or negative or len(token) > _MAX_DIGITS:
            continue
        if 1 <= int(token) < sentence_count:
            found.add(int(token))
    return sorted(found)


def hard_split(sentence: str, limit: int) -> list[str]:
    """Cut one overlong sentence into nearly equal parts of at most ``limit`` characters; they join back to it.

    No cut falls inside a run of ASCII letters and digits. The one exception is a run longer than
    ``limit`` itself: it stays whole, in a part longer than ``limit``.
    """
    parts: list[str] = []
    start = 0
    size = len(sentence)
    while size - start > limit:
        remaining = size - start
        ideal = start + remaining / -(-remaining // limit)
        legal = [
            at
            for at in range(start + 1, start + limit + 1)
            if not (_is_word_char(sentence[at - 1]) and _is_word_char(sentence[at]))
        ]
        if legal:
            cut = min(legal, key=lambda at: (abs(at - ideal), at))
        else:
            cut = next(
                (
                    at
                    for at in range(start + limit + 1, size)
                    if not (_is_word_char(sentence[at - 1]) and _is_word_char(sentence[at]))
                ),
                size,
            )
        parts.append(sentence[start:cut])
        start = cut
    if start < size or not parts:
        parts.append(sentence[start:])
    return parts


def apply_breaks(
    sentences: list[str],
    breaks: Iterable[int],
    min_chars: int,
    max_chars: int | None = None,
    split_long_sentences: bool = False,
) -> str:
    """Join sentences, with a blank line after each position that leaves both sides long enough.

    A paragraph still longer than ``max_chars`` is split further at sentence ends. With
    ``split_long_sentences`` a sentence longer than ``max_chars`` plus a small tolerance is cut too,
    after the break positions are applied, so the positions keep meaning "after sentence N" and no
    paragraph is a wall of text.
    """
    groups: list[list[str]] = []
    start = 0
    for position in sorted(set(breaks)):
        paragraph = "".join(sentences[start:position]).strip()
        rest = "".join(sentences[position:]).strip()
        if len(paragraph) >= min_chars and len(rest) >= min_chars:
            groups.append(sentences[start:position])
            start = position
    groups.append(sentences[start:])
    paragraphs: list[str] = []
    hard_limit = max_chars + _PARAGRAPH_TOLERANCE if max_chars and split_long_sentences else None
    for group in groups:
        if hard_limit:
            group = [piece for sentence in group for piece in hard_split(sentence, hard_limit)]
        for part in _split_long(group, max_chars, hard_limit) if max_chars else [group]:
            text = "".join(part).strip()
            if text:
                paragraphs.append(text)
    return "\n\n".join(paragraphs)


def _split_long(group: list[str], max_chars: int, hard_limit: int | None = None) -> list[list[str]]:
    total = sum(len(s) for s in group)
    if total <= (hard_limit or max_chars):
        return [group]
    pieces = -(-total // max_chars)  # even sizes read better than one full piece and a stub
    target = total / pieces
    parts: list[list[str]] = []
    current: list[str] = []
    size = 0
    for sentence in group:
        over_target = size + len(sentence) > target and len(parts) < pieces - 1
        if current and (over_target or (hard_limit and size + len(sentence) > hard_limit)):
            parts.append(current)
            current, size = [], 0
        current.append(sentence)
        size += len(sentence)
    parts.append(current)
    return parts


def group_windows(sentences: list[str], limit: int) -> list[list[str]]:
    """Group whole sentences into windows; a very long sentence gets its own."""
    windows: list[list[str]] = []
    current: list[str] = []
    size = 0
    for sentence in sentences:
        if current and size + len(sentence) > limit:
            windows.append(current)
            current, size = [], 0
        current.append(sentence)
        size += len(sentence)
    if current:
        windows.append(current)
    return windows


def _needs_space(left: str, right: str) -> bool:
    return bool(left and right) and left[-1].isascii() and left[-1].isalnum() and right[0].isascii() and right[0].isalnum()


def _join_lines(chunk: str) -> str:
    return _join_lines_with_ends(chunk)[0]


def _join_lines_with_ends(chunk: str) -> tuple[str, list[int]]:
    """The lines joined, and where each line's text ends, before any space put in front of the next line."""
    joined = ""
    ends: list[int] = []
    for line in chunk.splitlines():
        line = line.strip()
        joined += (" " if _needs_space(joined, line) else "") + line
        ends.append(len(joined))
    return joined, ends


class OllamaProofreader:
    def __init__(
        self,
        client: OllamaClient | None = None,
        chunk_chars: int = _CHUNK_CHARS,
        vocabulary: Callable[[], Vocabulary] = lambda: EMPTY,
        retry_pause: float = 3.0,
    ) -> None:
        self.client = client or OllamaClient()
        self.retry_pause = retry_pause
        self.chunk_chars = chunk_chars
        self._load_vocabulary = vocabulary
        self._vocabulary = EMPTY

    def release(self, model: str) -> None:
        try:
            self.client.unload(model)
        except OllamaError as exc:
            logger.info("Could not unload %s: %s", model, exc)

    def proofread(
        self, text: str, model: str, checkpoint: Path, on_progress: Callable[[int, int], None]
    ) -> ProofreadResult:
        # First, before the service: a word list that cannot be read stops the task with its own reason
        # (WordListUnreadable is not caught here). Read once, so one .md uses one word list.
        self._vocabulary = self._load_vocabulary()
        try:
            self._check_ready(model)
            return self._run(text, model, checkpoint, on_progress)
        except OllamaDown as exc:
            logger.info("Ollama is down: %s", exc)
            raise ProofreadBlocked(
                "校对服务（Ollama）没有启动。文字稿已保存。请先打开 Ollama，然后点“继续校对”。"
            ) from exc
        except OllamaModelMissing as exc:
            raise ProofreadBlocked(_missing_model_message(model)) from exc
        except OllamaTimeout as exc:
            logger.info("Ollama did not answer in time: %s", exc)
            raise ProofreadBlocked(TIMEOUT_MESSAGE) from exc
        except OllamaBusy as exc:
            logger.info("Ollama failed for now: %s", exc)
            raise ProofreadBlocked(BUSY_MESSAGE) from exc

    def _ask(self, request: Callable[[], T]) -> T:
        """Send ``request`` once more after a pause if the service failed for now.

        A timeout is not sent again: it has already waited a long time.
        """
        try:
            return request()
        except OllamaBusy as exc:
            logger.warning("Ollama failed for now, asking again: %s", exc)
            time.sleep(self.retry_pause)
            return request()

    def _check_ready(self, model: str) -> None:
        if model not in self._ask(self.client.models):
            raise OllamaModelMissing(model)

    def _run(self, text: str, model: str, checkpoint: Path, on_progress) -> ProofreadResult:
        cleaned = clean_fillers(clean_tics(text))
        # Fixes are looked for in joined lines, so a word split by a line break or a filler is found.
        # The pauses are worked out again on every run and never stored, so the checkpoint is unchanged.
        prepared = [fixed_with_pauses(c, self._vocabulary) for c in chunk_text(cleaned, self.chunk_chars) if content_chars(c)]
        chunks = [fixed for fixed, _ in prepared]
        state = _load_state(checkpoint, _fingerprint(chunks, self.chunk_chars))
        if state.get("v") != _STATE_VERSION:
            # Saved before failed text took part in paragraphing: positions stored around a failed chunk
            # count sentences of a different run, so they are asked again. Chunk results are kept as they are.
            if any(not entry["ok"] for entry in state["chunks"].values()):
                state["breaks"] = {}
            state["v"] = _STATE_VERSION

        for index, chunk in enumerate(chunks):
            key = str(index)
            if key not in state["chunks"]:
                state["chunks"][key] = self._proofread_chunk(chunk, model, index + 1, len(chunks), prepared[index][1])
                atomic_write_json(checkpoint, state)
            on_progress(index + 1, len(chunks))

        results = [state["chunks"][str(index)] for index in range(len(chunks))]
        pieces = [piece for item in results for piece in _pieces_of(item)]
        failed = sum(not piece["ok"] for piece in pieces)
        if chunks and failed == len(pieces):
            checkpoint.unlink(missing_ok=True)
            raise ProofreadBlocked(
                "这次校对一段都没有成功，所以没有生成校对稿。文字稿已保存。"
                "请确认 Ollama 正常运行，或在设置里换一个模型，然后点“继续校对”。"
            )
        paragraphs = self._paragraphs(results, model, state, checkpoint)
        markdown = "\n\n".join(paragraphs)
        return ProofreadResult(f"{markdown}\n" if markdown else "", failed, len(chunks))

    def _tidy_reply(self, sent: str, reply: str) -> str:
        """Rules again on the reply; each fix still counts once (PRD)."""
        cleaned = clean_fillers(clean_tics(_join_lines(reply)))
        return correct_terms(fix_reply(sent, cleaned, self._vocabulary))

    def _prompt(self) -> str:
        terms = self._vocabulary.all_terms()
        return _PROMPT + (_TERMS_NOTE.format(terms="、".join(terms)) if terms else "")

    def _proofread_chunk(self, chunk: str, model: str, number: int, total: int, pauses: Iterable[int] = ()) -> dict:
        """One checkpoint entry: the chunk as a whole, or in pieces after two rejections (PRD).

        ``number`` and ``total`` only label the log lines, which carry positions and outcomes, never text.
        """
        parts = self._pieces(chunk, model, list(pauses))
        _log_outcome(parts, number, total)
        if len(parts) == 1:
            return {"text": parts[0]["text"], "ok": parts[0]["ok"]}
        text = ""
        for part in parts:
            text += (" " if _needs_space(text, part["text"]) else "") + part["text"]
        return {"text": text, "ok": all(part["ok"] for part in parts), "parts": parts}

    def _pieces(self, piece: str, model: str, pauses: list[int]) -> list[dict]:
        """Proofread ``piece``; if both tries are rejected, each half of it in turn.

        ``pauses`` are positions in ``piece``; each half gets its own, counted from its own start.
        """
        text = self._attempts(piece, model)
        if text is not None:
            return [{"text": text, "ok": True, "how": "model"}]
        halves = split_half(piece, pauses) if len(piece) > _MIN_SPLIT_CHARS else None
        if halves is None:
            return [self._last_resort(piece, model)]
        cut = len(halves[0])
        return self._pieces(halves[0], model, [at for at in pauses if at < cut]) + self._pieces(
            halves[1], model, [at - cut for at in pauses if at > cut]
        )

    def _last_resort(self, piece: str, model: str) -> dict:
        """A smallest piece the model could not do: one request for punctuation only (PRD).

        An accepted reply is tidied like any other; otherwise the rule-cleaned original stays,
        counted as not proofread.
        """
        reply = self._rescue(piece, model)
        if reply is not None:
            return {"text": self._tidy_reply(piece, reply), "ok": True, "how": "rescue"}
        return {"text": piece, "ok": False, "how": "kept"}

    def _rescue(self, piece: str, model: str) -> str | None:
        """The raw reply if it only added punctuation to ``piece``, else None. Errors of the service pass through."""
        prompt = _PUNCT_PROMPT + TEXT_MARKER + piece
        try:
            reply = self._ask(lambda: self.client.generate(model, prompt))
        except _NOT_THIS_CHUNK:
            raise
        except OllamaError as exc:
            logger.warning("Punctuation-only request failed: %s", exc)
            return None
        # Judged on the reply as it came, before any tidying could make a changed reply match.
        if not reply or not reply.strip():
            return None
        if any(mark in reply and mark not in piece for mark in _FORMATTING) or not same_content(piece, reply):
            logger.warning("Punctuation-only request changed the content; rejected")
            return None
        return reply

    def _attempts(self, piece: str, model: str) -> str | None:
        """The tidied reply of the first accepted try, or None. Errors of the service pass through."""
        for attempt in range(_ATTEMPTS):
            prompt = self._prompt() + (_RETRY_NOTE if attempt else "") + TEXT_MARKER + piece
            try:
                reply = self._ask(lambda: self.client.generate(model, prompt))
            except _NOT_THIS_CHUNK:
                raise
            except OllamaError as exc:
                logger.warning("Proofreading attempt %d failed: %s", attempt + 1, exc)
                continue
            if reply and is_lossless(piece, reply):
                return self._tidy_reply(piece, reply)
            logger.warning("Proofreading attempt %d changed the content; rejected", attempt + 1)
        return None

    def _paragraphs(self, results: list[dict], model: str, state: dict, checkpoint: Path) -> list[str]:
        """All the text, failed pieces included, is paragraphed as one run (PRD line 50)."""
        run = ""
        for item in results:
            run += (" " if _needs_space(run, item["text"]) else "") + item["text"]
        text = self._paragraph_run(run, 0, model, state, checkpoint) if run.strip() else ""
        return [text] if text else []

    def _paragraph_run(self, run: str, run_index: int, model: str, state: dict, checkpoint: Path) -> str:
        sentences = split_sentences(run)
        breaks: list[int] = []
        offset = 0
        for window_index, window in enumerate(group_windows(sentences, _BREAK_WINDOW_CHARS)):
            key = f"{run_index}/{window_index}"
            if key not in state["breaks"]:
                state["breaks"][key] = self._window_breaks(window, model)
                atomic_write_json(checkpoint, state)
            breaks.extend(offset + position for position in state["breaks"][key])
            offset += len(window)
        return apply_breaks(
            sentences, breaks, _MIN_PARAGRAPH_CHARS, _MAX_PARAGRAPH_CHARS, split_long_sentences=True
        )

    def _window_breaks(self, window: list[str], model: str) -> list[int]:
        if len(window) < 2:
            return []
        numbered = "\n".join(f"{i}. {' '.join(s.split())}" for i, s in enumerate(window, start=1))
        try:
            reply = self._ask(lambda: self.client.generate(model, _BREAK_PROMPT + numbered))
        except _NOT_THIS_CHUNK:
            raise
        except OllamaError as exc:
            logger.warning("Paragraph request failed, leaving this part unbroken: %s", exc)
            return []
        return parse_breaks(reply, len(window))


def _missing_model_message(model: str) -> str:
    return (
        f"校对服务里没有模型 {model}。文字稿已保存。"
        f"请在命令行运行 ollama pull {model}，或在设置里换一个模型，然后点“继续校对”。"
    )


def _log_outcome(parts: list[dict], number: int, total: int) -> None:
    """How a chunk that needed more than the first two tries ended; a chunk accepted at once logs nothing."""
    if len(parts) > 1 and any(part["ok"] for part in parts):
        logger.info("chunk %d/%d recovered by splitting into %d pieces", number, total, len(parts))
    for position, part in enumerate(parts, start=1):
        if part["how"] == "rescue":
            logger.info("chunk %d/%d piece %d/%d rescued by the punctuation-only request", number, total, position, len(parts))
        elif part["how"] == "kept":
            logger.warning(
                "chunk %d/%d piece %d/%d (%d characters) could not be proofread; the original is kept",
                number, total, position, len(parts), len(part["text"]),
            )


def _pieces_of(entry: dict) -> list[dict]:
    """The pieces of a checkpoint entry; an entry from before splitting is one piece."""
    return entry.get("parts") or [entry]


def _fingerprint(chunks: list[str], chunk_chars: int) -> str:
    """Covers the text as sent, after the fixes: a changed fix redoes the task, a re-saved encoding does not."""
    sent = "\x00".join(chunks)
    return hashlib.sha256(f"{chunk_chars}\n{sent}".encode("utf-8")).hexdigest()


def _load_state(checkpoint: Path, fingerprint: str) -> dict:
    empty = {"fingerprint": fingerprint, "chunks": {}, "breaks": {}, "v": _STATE_VERSION}
    if not checkpoint.exists():
        return empty
    try:
        state = read_json(checkpoint)
    except (ValueError, OSError):
        return empty
    if not isinstance(state, dict) or state.get("fingerprint") != fingerprint:
        return empty
    return state
