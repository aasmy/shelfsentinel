# guardrail: every claim the llm makes must point at a frame we actually sent, or it gets dropped

import re

ALLOWED_CLAIMS = {"item_taken", "item_put_back", "item_hidden", "item_taken_out"}

# llm is guessing, not seeing
HEDGE_WORDS = re.compile(r"\b(appears?|appearing|seems?|seemingly|presumably|likely|possibly|probably|suggest\w*|may|might|could)\b", re.I)

# a hiding claim has to say the item went into something. "brings hand toward the waist" is a hand
# moving, not hiding, and was the most common false hide
INTO_SOMETHING = re.compile(r"\b(into|inside|in(?:to)?\s+(?:a|an|the|their|his|her|its)\b|under|tucks?|tucked|stuff\w*|"
                            r"pocket\w*|bag|jacket|coat|hoodie|sleeve|waistband|clothing|shirt|pants)\b", re.I)
MOVING_TOWARD = re.compile(r"\b(toward|towards|near|next to|close to|brings? (?:the |their |his |her )?hand)\b", re.I)

# behaviour only: no words about who the person is (proposal: appearance words removed)
PERSON_WORDS = re.compile(r"\b(man|woman|men|women|girl|boy|lady|guy|male|female)\b", re.I)
APPEARANCE = re.compile(r"[^.,;]*\b(wearing|dressed|skin|hair|beard|ethnic\w*|elderly)\b[^.,;]*[.,;]?", re.I)


def clean_text(text):
    text = APPEARANCE.sub("", text or "")
    text = PERSON_WORDS.sub("person", text)
    return re.sub(r"\s{2,}", " ", text).strip(" ,;")


def _as_bool(value):
    # some providers send "true" / "false" as text, and bool("false") is True in python
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return bool(value)


def verify(response, frame_times):
    """Check one llm answer against the frames that were sent.

    response: {"clear_view": bool, "claims": [{"claim": str, "frame": int (1 based), "what": str}], ...}
    frame_times: times (s) of the frames we sent, in order
    returns (kept, dropped, clear_view)
    """
    clear_view = _as_bool(response.get("clear_view", False))
    kept, dropped = [], []

    for c in response.get("claims", []) or []:
        claim = c.get("claim")
        frame = c.get("frame")
        if isinstance(frame, str) and frame.strip().isdigit():
            frame = int(frame)
        what = clean_text(c.get("what", ""))
        entry = {"claim": claim, "what": what}

        if claim not in ALLOWED_CLAIMS:
            dropped.append({**entry, "reason": "unknown claim"})
        elif not isinstance(frame, int) or not 1 <= frame <= len(frame_times):
            dropped.append({**entry, "reason": "no valid frame cited"})
        elif HEDGE_WORDS.search(c.get("what", "")):
            dropped.append({**entry, "frame_time": frame_times[frame - 1], "reason": "hedged, not seen"})
        elif claim == "item_hidden" and not clear_view:
            dropped.append({**entry, "frame_time": frame_times[frame - 1], "reason": "view not clear"})
        elif claim == "item_hidden" and (not INTO_SOMETHING.search(c.get("what", ""))
                                         or (MOVING_TOWARD.search(c.get("what", ""))
                                             and not re.search(r"\b(into|inside)\b", c.get("what", ""), re.I))):
            dropped.append({**entry, "frame_time": frame_times[frame - 1], "reason": "hide not shown going into anything"})
        else:
            kept.append({**entry, "frame_time": frame_times[frame - 1]})

    return kept, dropped, clear_view
