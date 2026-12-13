"""Cross-check recognition with an independent second model and fuse low-confidence words.

The primary run (Whisper) gives words with probabilities; the candidate run
(ReazonSpeech) is aligned to each line by time and compared word by word
(UniDic tokens).  A primary word span is replaced only when
  * the two models disagree on it, and
  * the primary model's own probability for it is below ``threshold``, and
  * the candidate replacement is not filler / an isolated kana artefact.
Every substitution is recorded on the line (flag ``fused`` with before→after
and the scores); raw recognition is never modified, and edited, approved or
locked lines are never touched.  Lines where the models disagree but nothing
was replaced get the alternative recorded as a candidate for review.
"""

from __future__ import annotations

import difflib
import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from ..project.store import Project, ProjectError
from ..timebase import TimeBase

FILLER_POS = {"感動詞", "補助記号"}
PAD = 0.0  # candidate characters must fall inside the (speech-clipped) line span


@dataclass
class FuseResult:
    candidate_run: str
    lines_checked: int
    lines_changed: int
    replacements: int
    disagreements: int

    def to_json(self) -> dict:
        return dict(self.__dict__)


def _char_probs(text: str, words: list[dict]) -> list[float | None]:
    probs: list[float | None] = [None] * len(text)
    pos = 0
    for w in words:
        wt = (w.get("text") or "").strip()
        if not wt:
            continue
        idx = text.find(wt, pos)
        if idx < 0 or idx - pos > 3:
            continue
        for k in range(len(wt)):
            probs[idx + k] = w.get("prob")
        pos = idx + len(wt)
    return probs


def _tokens(text: str):
    from ..japanese.morph import tokenize
    out, off = [], 0
    for t in tokenize(text):
        i = text.find(t.surface, off)
        if i < 0:
            continue
        out.append((t.surface, i, i + len(t.surface), t.pos1))
        off = i + len(t.surface)
    return out


def _reading(text: str) -> str:
    from ..japanese.morph import tokenize
    from ..japanese.romaji import to_katakana
    return "".join((t.pron or t.kana or to_katakana(t.surface)) for t in tokenize(text)) if text else ""


_VOWEL_OF = {}
for _row, _v in (("アカサタナハマヤラワガザダバパァャ", "ア"), ("イキシチニヒミリギジヂビピィ", "イ"),
                 ("ウクスツヌフムユルグズヅブプゥュヴ", "ウ"), ("エケセテネヘメレゲゼデベペェ", "エ"),
                 ("オコソトノホモヨロヲゴゾドボポォョ", "オ")):
    for _c in _row:
        _VOWEL_OF[_c] = _v


def _norm_reading(r: str) -> str:
    """Spelling-insensitive pronunciation: long vowels as ー (メエ/メー/メイ→メー, オウ→オー)."""
    out = []
    for ch in r:
        prev = out[-1] if out else ""
        v = _VOWEL_OF.get(prev)
        if ch in "アイウエオ" and v and (ch == v or (v == "エ" and ch == "イ") or (v == "オ" and ch == "ウ")):
            out.append("ー")
        else:
            out.append(ch)
    return "".join(out)


def _same_sound(a: str, b: str) -> bool:
    return _norm_reading(_reading(a)) == _norm_reading(_reading(b))


def _has_kanji(s: str) -> bool:
    return any("一" <= c <= "鿿" or c in "々〆" for c in s)


def _spelling_variant(a: str, b: str) -> bool:
    """Same pronunciation AND no competing word choice: kana vs kanji, long-vowel notation,
    digits vs kanji numerals.  Two different kanji words that sound alike (兆/丁) are NOT
    spelling variants — that dispute is about meaning and is settled by confidence."""
    if not _same_sound(a, b):
        return False
    import unicodedata
    na, nb = unicodedata.normalize("NFKC", a), unicodedata.normalize("NFKC", b)
    if na == nb:
        return True
    if not (_has_kanji(a) and _has_kanji(b)):
        return True
    return _norm_digits(na) == _norm_digits(nb)


_KANJI_DIGITS = str.maketrans("〇一二三四五六七八九", "0123456789")


def _norm_digits(s: str) -> str:
    return s.translate(_KANJI_DIGITS)


def _edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _is_kana(ch: str) -> bool:
    return "぀" <= ch <= "ヿ"


def fuse_text(primary: str, probs: list[float | None], candidate: str,
              threshold: float = 0.5, disputes: list | None = None,
              candidate_probs: list[float | None] | None = None,
              trust_candidate: float | None = None) -> tuple[str, list[dict]]:
    """Return (fused text, changes).  Pure function; used by the service and tests.

    Character-level alignment, widened to whole primary words; replaced only on
    *acoustic* disagreement (different UniDic pronunciation) where the primary
    model was unsure.  Same-sounding spelling variants (視覚/しかく) are kept.
    """
    if not candidate or primary == candidate:
        return primary, []
    pt = _tokens(primary)
    if not pt:
        return primary, []
    tok_of = [0] * len(primary)
    for k, (_s, a, b, _p) in enumerate(pt):
        for i in range(a, b):
            tok_of[i] = k
    sm = difflib.SequenceMatcher(None, primary, candidate, autojunk=False)
    regions: list[list[int]] = []  # [pa, pb, ca, cb]
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            continue
        if op == "insert":  # candidate-only text: attach to the neighbouring primary word, if any
            if i1 >= len(primary):
                continue
            i2 = i1 + 1
            j2 = j2 + 1 if j2 < len(candidate) else j2
        # widen to whole primary tokens
        a = pt[tok_of[i1]][1]
        b = pt[tok_of[max(i1, i2 - 1)]][2]
        ca = j1 - (i1 - a)
        cb = j2 + (b - i2)
        ca, cb = max(0, ca), min(len(candidate), cb)
        if regions and a <= regions[-1][1]:
            regions[-1][1] = max(regions[-1][1], b)
            regions[-1][3] = max(regions[-1][3], cb)
        else:
            regions.append([a, b, ca, cb])
    edits, changes = [], []
    for a, b, ca, cb in regions:
        edge = a == 0 or b >= len(primary)  # neighbouring lines can bleed in at the edges
        old = primary[a:b]
        new = candidate[ca:cb]
        if _spelling_variant(new, old):
            continue  # kanji vs kana, long-vowel notation, numerals: not a disagreement
        if edge and (new in old or old in new):
            continue  # truncated/extended at the window edge, not a different word
        # stutter artefact: extra leading kana before a kanji word ("げ現金" for "元金")
        while len(new) > len(old) and new and _is_kana(new[0]) and old and not _is_kana(old[0]):
            new = new[1:]
        span_probs = [p for p in probs[a:b] if p is not None]
        cand_probs = [p for p in (candidate_probs or [])[ca:cb] if p is not None]
        if not new or new == old:
            continue
        if trust_candidate is None and not span_probs:
            continue
        if len(new) > 3 * len(old) + 2:
            continue
        if all(t[3] in FILLER_POS for t in _tokens(new)):
            continue
        if _spelling_variant(new, old):
            continue
        r_old, r_new = _norm_reading(_reading(old)), _norm_reading(_reading(new))
        if edge and r_old != r_new and (r_old.startswith(r_new) or r_old.endswith(r_new)
                                        or r_new.startswith(r_old) or r_new.endswith(r_old)):
            continue  # truncated at the window edge (キリ→リ, サイゴ→イゴ)
        limit = 1 if edge else max(1, round(0.4 * len(r_old)))
        if _edit_distance(r_old, r_new) > limit:
            continue  # sounds too different: likely misalignment, not a mishearing
        if abs(len(new) - len(old)) > (1 if edge else 2):
            continue
        unsure_primary = bool(span_probs) and min(span_probs) < threshold
        sure_candidate = (trust_candidate is not None and bool(cand_probs)
                          and min(cand_probs) >= trust_candidate)
        if not (unsure_primary or sure_candidate):
            if disputes is not None:
                disputes.append({"primary": old, "candidate": new})
            continue
        edits.append((a, b, new))
        changes.append({"from": old, "to": new,
                        "primary_min_prob": round(min(span_probs), 3) if span_probs else None,
                        "candidate_min_prob": round(min(cand_probs), 3) if cand_probs else None})
    if not edits:
        return primary, []
    out, cursor = [], 0
    for a, b, new in edits:
        out.append(primary[cursor:a])
        out.append(new)
        cursor = b
    out.append(primary[cursor:])
    return "".join(out), changes


def fuse(project_path: Path, candidate_run_id: str, threshold: float = 0.5) -> FuseResult:
    with Project.open(project_path) as proj:
        runs = {r["id"]: r for r in proj.runs()}
        cand = runs.get(candidate_run_id)
        if not cand:
            raise ProjectError("candidate run not found")
        ctb = TimeBase(cand["tb_num"], cand["tb_den"])
        corigin = Fraction(json.loads(cand["audio_json"])["origin"])
        cchars: list[tuple[float, str]] = []  # absolute seconds, char
        for raw in proj.raw_segments(candidate_run_id):
            for w in json.loads(raw["words_json"] or "[]"):
                if w.get("start") is None:
                    continue
                t = float(corigin) + float(w["start"])
                for ch in (w.get("text") or ""):
                    cchars.append((t, ch))
        cchars.sort()
        checked = changed = reps = disagree = 0
        raw_cache: dict[str, tuple[str, list]] = {}
        with proj.edit("Cross-check recognition") as g:
            for seg in proj.segments():
                if seg.run_id == candidate_run_id or not seg.raw_segment_id or seg.locks:
                    continue
                if seg.review_state not in ("new", "flagged"):
                    continue
                if seg.raw_segment_id not in raw_cache:
                    raw = proj.raw_segment(seg.raw_segment_id)
                    raw_cache[seg.raw_segment_id] = (raw["text"], json.loads(raw["words_json"] or "[]"))
                rtext, rwords = raw_cache[seg.raw_segment_id]
                span = seg.formatting.get("raw_span") or [0, len(rtext)]
                lead = len(rtext) - len(rtext.lstrip())
                a, b = span[0] - lead, span[1] - lead
                stripped = rtext.strip()
                if stripped[a:b].strip() != seg.text_ja:
                    continue  # line text no longer matches recognition (edited/merged): leave alone
                probs = _char_probs(stripped, rwords)[a:b]
                off = len(stripped[a:b]) - len(stripped[a:b].lstrip())
                probs = probs[off:off + len(seg.text_ja)]
                s, e = float(seg.start) - PAD, float(seg.end) + PAD
                cand_text = "".join(ch for t, ch in cchars if s <= t <= e)
                checked += 1
                if not cand_text:
                    continue
                disputes: list = []
                fused, changes = fuse_text(seg.text_ja, probs, cand_text, threshold, disputes)
                differs = bool(disputes)
                if not changes and not differs:
                    continue
                before = seg.snapshot()
                cands = [c for c in seg.formatting.get("candidates", []) if c.get("run") != candidate_run_id]
                cands.append({"run": candidate_run_id, "engine": cand["engine"], "text": cand_text})
                seg.formatting["candidates"] = cands
                if changes:
                    seg.text_ja = fused
                    seg.flags = [f for f in seg.flags if f.get("code") != "fused"] + [{
                        "code": "fused", "heuristic": True,
                        "detail": "second model used: " + "; ".join(
                            f"{c['from']}→{c['to']} (first p={c['primary_min_prob']}, "
                            f"second p={c['candidate_min_prob']})" for c in changes)}]
                    for tr in seg.translations.values():
                        if isinstance(tr, dict):
                            tr["stale"] = True
                    if seg.romaji is not None:
                        seg.romaji_stale = True
                    changed += 1
                    reps += len(changes)
                elif differs:
                    disagree += 1
                    if not any(f.get("code") == "disagree" for f in seg.flags):
                        seg.flags = seg.flags + [{"code": "disagree", "heuristic": True,
                                                  "detail": "second model heard: " + "; ".join(
                                                      f"{d['candidate']} (not {d['primary']})" for d in disputes)}]
                        if seg.review_state == "new":
                            seg.review_state = "flagged"
                g.update(seg, before)
        return FuseResult(candidate_run_id, checked, changed, reps, disagree)


def crosscheck_project(project_path: Path, preset: str = "reazon", threshold: float = 0.5,
                      progress=None, cancel=None) -> list[FuseResult]:
    """Run a second recogniser over each primary run's range and fuse low-confidence words."""
    from .transcribe import TranscribeRequest, transcribe
    progress = progress or (lambda f, s: None)
    with Project.open(project_path) as proj:
        runs = [r for r in proj.runs() if r["status"] == "done"]
        primary = [r for r in runs if r["preset"] != preset]
        jobs = []
        for r in primary:
            src = proj.source(r["source_id"])
            tb = TimeBase(r["tb_num"], r["tb_den"])
            jobs.append((Path(src["path"]), r["stream_index"], tb.to_seconds(r["range_start_ticks"]),
                         tb.to_seconds(r["range_end_ticks"]) if r["range_end_ticks"] is not None else None))
    if not jobs:
        raise ProjectError("no primary recognition run to cross-check")
    out = []
    for i, (media, stream, start, end) in enumerate(jobs):
        if not media.is_file():
            raise ProjectError(f"media not found: {media}")
        res = transcribe(TranscribeRequest(media=media, project=project_path, stream_index=stream, start=start,
                                           end=end, preset=preset, candidate_only=True),
                         lambda f, s, i=i: progress((i + 0.8 * f) / len(jobs), f"second opinion: {s}"), cancel)
        out.append(fuse(project_path, res.run_id, threshold))
        progress((i + 1) / len(jobs), "fused")
    return out


def _norm(s: str) -> str:
    return "".join(ch for ch in s if ch.isalnum())
