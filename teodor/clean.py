"""LLM cleanup pass over Whisper subtitle text.

Whisper decodes in chunks and picks a tokenization, so when the acoustics are
ambiguous the language-model half wins and it emits the more *common* sequence:

    "the black car the night"  <- "the blacker the night"
    "Howard Letnick"           <- "Howard Lutnick"
    "putting a chi in a copahooda" <- "putting a chip in a computer"

Those are fixable in text, because the correct reading is usually obvious in
context. This module sends subtitle cards to a text LLM in context windows and
applies only the corrections that survive a set of local guardrails.

Order matters: this runs BEFORE profanity detection. The SRT text is what
points defuse at the time windows worth re-analysing acoustically, so a
correction that restores a mangled swear ("ducking" -> "fucking") is the
difference between a mute and a missed mute. It therefore never censors, never
rewords and never touches timestamps.

Guardrails (all of them earned from real failures -- see the guardrails below):
  * word deltas are recomputed locally; the model's own wc_delta is not trusted
  * corrections that add a word the original never had are rejected
  * corrections that drop more than 3 words are rejected
  * corrections whose text grows past 1.4x are rejected
  * line breaks are re-derived (42 chars, 2 lines) instead of rejected, because
    the model reflows constantly

Public entry points:
    clean_cards(cards, ...)      -> CleanResult
    clean_srt(path, ...)         -> CleanResult (reads and rewrites SRT files)
"""
import difflib
import json
import os
import re
import sys
import time
import urllib.request

DEFAULT_BASE_URL = "https://inference-api.nousresearch.com/v1"
# Together-hosted route. The ":US" id is the Fireworks-hosted US SKU: same
# weights, 3.4x the price, measured slower per request. Append :US when
# US-hosted inference is a requirement.
DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash"
CHUNK = 25          # cards per request
CONTEXT = 8         # preceding cards sent as context only
MAX_TOKENS = 20000  # cap on completion tokens, reasoning included

SYSTEM = """You fix automatic speech recognition (ASR) errors in English TV subtitles.

Fix ONLY words that are clearly misheard. The error classes that matter:
1. Wrong word boundaries: "the black car the night" -> "the blacker the night"
2. Homophones / near-homophones: "Letnick" -> "Lutnick", "there" -> "their"
3. Mangled proper nouns: real people, brands, shows, places, character names

Hard rules:
- Never reword, rephrase, tighten, or improve style. The text must say what the
  speaker said, not a better version of it.
- Never change meaning, tense, or word order.
- Never change numbers.
- Keep profanity exactly as written. Never censor it, never add it, never
  soften it. A censored swear becomes a missed mute downstream.
- Prefer fixes that keep the same number of words. If a wrong split has to merge
  or split words, still do it and set "wc_delta" to the change in word count.
- Do not add or remove lines from a card.
- If a line reads fine, omit it. Do not invent corrections to seem useful.
- Only correct ids in the requested range.

Return strict JSON, no prose:
{"corrections":[{"id":<int>,"text":"<full corrected line>","reason":"<short>","wc_delta":<int>}]}
Use \\n inside "text" for line breaks inside a subtitle card."""


class CleanResult:
    def __init__(self, cards, fixes, spend):
        self.cards = cards          # cleaned cards (id/ts/text), ready to write
        self.fixes = fixes          # every correction, with reject verdicts
        self.spend = spend          # cost / tokens from the provider's usage

    @property
    def applied(self):
        return [f for f in self.fixes if not f.get("reject")]

    @property
    def rejected(self):
        return [f for f in self.fixes if f.get("reject")]


def show_name_for(video_file):
    """Best-effort show name for the cleanup prompt: the library folder.

    Library layout is <show>/Season NN/file.mkv, so step up out of a season
    folder when the parent looks like one.
    """
    parent = os.path.dirname(os.path.abspath(video_file))
    if re.search(r"(?i)^(season|series|s)\s*\d+$", os.path.basename(parent)):
        return os.path.basename(os.path.dirname(parent))
    return os.path.basename(parent)


def resolve_key(explicit=None):
    """Key resolution lives here so callers never put a secret on a command line."""
    if explicit:
        return explicit
    if os.environ.get("NOUS_API_KEY"):
        return os.environ["NOUS_API_KEY"]
    env = os.path.expanduser("~/.hermes/.env")
    try:
        with open(env, encoding="utf-8-sig") as fh:
            for line in fh:
                if line.startswith("NOUS_API_KEY="):
                    return line.split("=", 1)[1].strip().strip("'\"")
    except OSError:
        pass
    raise SystemExit("no API key: pass --api-key, set $NOUS_API_KEY, or put "
                     "NOUS_API_KEY in " + env)


def wc(text):
    return len(text.split())


def inserts_text(before, after):
    """True if the correction adds words the original never had.

    Observed failure: the model prepended "Hi there." to a card while merging
    "Sky Bite" -> "SkyBites", netting zero words changed, so a plain word-count
    check sails straight past it.
    """
    sm = difflib.SequenceMatcher(a=before.split(), b=after.split(), autojunk=False)
    return any(tag == "insert" for tag, *_ in sm.get_opcodes())


def annotate(fix, before):
    """Attach local-truth deltas and the reject verdict to one correction."""
    fix["before"] = before
    real = wc(fix["text"]) - wc(before)
    fix["model_wc_delta"] = fix.get("wc_delta")
    fix["wc_delta"] = real
    fix["line_delta"] = len(fix["text"].splitlines()) - len(before.splitlines())
    if fix["model_wc_delta"] != real:
        fix["note"] = "model delta disagreed; local value used"
    if inserts_text(before, fix["text"]):
        fix["reject"] = "inserts text (review)"
    elif real > 0:
        fix["reject"] = "adds words (review)"
    elif real < -3:
        fix["reject"] = "word delta too large"
    elif len(fix["text"]) > 1.4 * len(before):
        fix["reject"] = "text grew too much"
    return fix


def rewrap(text, width=42, max_lines=2):
    """Re-flow a corrected card to the toolkit's shape (42 chars, 2 lines).

    Matches generate_subs.reflow_segments' per-line budget, so a corrected card
    keeps the same on-screen shape as the one it replaces. The model collapses
    two-line cards onto one line constantly, which is why line breaks are
    re-derived here rather than treated as an error.
    """
    lines, cur = [], ""
    for word in text.split():
        if cur and len(cur) + 1 + len(word) > width:
            lines.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}".strip()
    if cur:
        lines.append(cur)
    if len(lines) > max_lines:
        lines = lines[:max_lines - 1] + [" ".join(lines[max_lines - 1:])]
    return "\n".join(lines)


def call(base_url, key, model, messages, timeout=300, max_tokens=MAX_TOKENS,
         reasoning_effort=None, reasoning=None):
    body = {"model": model, "messages": messages, "temperature": 0}
    if max_tokens:
        body["max_tokens"] = max_tokens
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    if reasoning:
        body["reasoning"] = reasoning
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer " + key,
                 "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def clean_cards(cards, model=DEFAULT_MODEL, base_url=DEFAULT_BASE_URL, key=None,
                chunk=CHUNK, context=CONTEXT, show=None, max_tokens=MAX_TOKENS,
                reasoning_effort=None, reasoning=None, log_path=None,
                verbose=True):
    """Clean a list of subtitle cards: [{"id": int, "ts": str, "text": str}].

    Returns a CleanResult whose .cards carry the corrected text (rejected
    corrections are left out). Timestamps are never touched.
    """
    if not cards:
        return CleanResult([], [], {})
    key = resolve_key(key)
    out = [dict(c) for c in cards]
    by_id = {c["id"]: c for c in out}
    ids = sorted(by_id)
    lo, hi = ids[0], ids[-1]
    fixes = []
    spend = {"cost": 0.0, "in": 0, "out": 0, "reasoning": 0}
    log = open(log_path, "a", encoding="utf-8") if log_path else None
    t0 = time.time()
    calls = 0
    try:
        for start in range(lo, hi + 1, chunk):
            end = min(start + chunk - 1, hi)
            window = [c for c in out if start - context <= c["id"] <= end]
            if not window:
                continue
            payload = "\n".join(f"[{c['id']}] {c['text']}" for c in window)
            user = (f"Show: {show or 'an English-language TV show'}.\n"
                    f"Correct cards {start}-{end} only. Earlier cards are "
                    f"context only.\n\n{payload}")
            data = None
            for attempt in (1, 2):   # a chunk with no parseable JSON is common
                try:
                    resp = call(base_url, key, model,
                                [{"role": "system", "content": SYSTEM},
                                 {"role": "user", "content": user}],
                                max_tokens=max_tokens,
                                reasoning_effort=reasoning_effort,
                                reasoning=reasoning)
                    usage = resp.get("usage") or {}
                    spend["cost"] += usage.get("cost") or 0
                    spend["in"] += usage.get("prompt_tokens") or 0
                    spend["out"] += usage.get("completion_tokens") or 0
                    spend["reasoning"] += ((usage.get("completion_tokens_details") or {})
                                           .get("reasoning_tokens") or 0)
                    data = json.loads(re.search(
                        r"\{.*\}", resp["choices"][0]["message"]["content"],
                        re.S).group(0))
                    break
                except Exception as exc:
                    if verbose:
                        print(f"  [{start}-{end}] attempt {attempt} failed: {exc}",
                              file=sys.stderr, flush=True)
            if data is None:
                continue
            calls += 1
            got = []
            for fix in data.get("corrections", []):
                cid = fix.get("id")
                if cid not in by_id or not (start <= cid <= end):
                    continue
                if not fix.get("text"):
                    continue
                if fix["text"].strip() == by_id[cid]["text"].strip():
                    continue        # no-op "correction"
                fix = annotate(fix, by_id[cid]["text"])
                got.append(fix)
                fixes.append(fix)
                if log:
                    log.write(json.dumps(fix) + "\n")
            for fix in got:
                if not fix.get("reject"):
                    by_id[fix["id"]]["text"] = rewrap(fix["text"])
            if log:
                log.flush()
            if verbose:
                print(f"  [{start}-{end}] {len(got)} fixes "
                      f"({time.time() - t0:.0f}s, {calls} calls)", flush=True)
    finally:
        if log:
            log.close()
    return CleanResult(out, fixes, spend)


###############################################################################
#                            SRT FILE HELPERS                                
###############################################################################
def parse_srt(path):
    cards = []
    with open(path, encoding="utf-8-sig") as fh:
        for block in re.split(r"\r?\n\r?\n", fh.read().strip()):
            lines = block.splitlines()
            if len(lines) < 3 or not lines[0].strip().isdigit():
                continue
            cards.append({"id": int(lines[0].strip()),
                          "ts": lines[1].strip(),
                          "text": "\n".join(lines[2:])})
    return cards


def write_srt(cards, path):
    with open(path, "w", encoding="utf-8") as fh:
        for c in cards:
            fh.write(f"{c['id']}\n{c['ts']}\n{c['text']}\n\n")


def clean_srt(path, out_path=None, log_path=None, **kwargs):
    """Clean an SRT file. Defaults to writing the result back over `path`."""
    cards = parse_srt(path)
    if not cards:
        raise SystemExit("no subtitle cards parsed from " + path)
    result = clean_cards(cards, log_path=log_path, **kwargs)
    write_srt(result.cards, out_path or path)
    return result


def clean_segments(segments, log_path=None, **kwargs):
    """Clean generate_subs-style segments [(start, end, text)] in place.

    Timings pass straight through; only the text is replaced.
    """
    cards = [{"id": i, "ts": "", "text": seg[2]} for i, seg in enumerate(segments, 1)]
    result = clean_cards(cards, log_path=log_path, **kwargs)
    text_by_id = {c["id"]: c["text"] for c in result.cards}
    return [(seg[0], seg[1], text_by_id[i]) for i, seg in enumerate(segments, 1)], result


def summarize(result):
    lines = [f"cleanup: {len(result.applied)} applied, "
             f"{len(result.rejected)} rejected, "
             f"${result.spend.get('cost', 0):.4f} "
             f"({result.spend.get('in', 0):,} in / "
             f"{result.spend.get('out', 0):,} out, "
             f"{result.spend.get('reasoning', 0):,} reasoning)"]
    for fix in result.fixes:
        mark = f"  [REJECTED: {fix['reject']}]" if fix.get("reject") else ""
        lines.append(f"  [{fix['id']}] {fix['wc_delta']:+d} "
                     f"{fix.get('reason', '')}{mark}")
    return "\n".join(lines)


def main():
    import argparse
    ap = argparse.ArgumentParser(description="LLM cleanup pass over an SRT")
    ap.add_argument("srt")
    ap.add_argument("--out", default=None, help="write here (default: in place)")
    ap.add_argument("--log", default=None, help="JSONL change log")
    ap.add_argument("--show", default=None)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--chunk", type=int, default=CHUNK)
    ap.add_argument("--context", type=int, default=CONTEXT)
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--reasoning", default=None)
    args = ap.parse_args()
    reasoning = None
    if args.reasoning:
        reasoning = ({"enabled": False} if args.reasoning.lower() == "off"
                     else {"effort": args.reasoning})
    result = clean_srt(args.srt, out_path=args.out, log_path=args.log,
                       model=args.model, base_url=args.base_url, key=args.api_key,
                       chunk=args.chunk, context=args.context,
                       show=args.show, max_tokens=args.max_tokens,
                       reasoning_effort=args.reasoning_effort,
                       reasoning=reasoning)
    print(summarize(result))


if __name__ == "__main__":
    main()
