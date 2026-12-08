import re
from typing import Dict, Any

HINDI_ROMAN_MARKERS = {
    "hai", "hain", "nahi", "nahin", "kya", "kaise", "kyu", "kyun", "aur",
    "lekin", "magar", "bhai", "yaar", "acha", "accha", "theek", "thik",
    "mera", "meri", "mere", "tera", "tumhara", "hamara", "hum", "tum",
    "aap", "kar", "karo", "karna", "raha", "rahi", "rahe", "tha", "thi",
    "the", "ko", "ka", "ki", "ke", "se", "mein", "me", "par", "pe", "bhi",
    "hi", "toh", "to", "abhi", "bahut", "bohot", "sab", "kuch", "koi"
}

BHOJPURI_MAITHILI_MARKERS = {
    "ba", "bani", "bate", "rauwa", "hamar", "tohar", "kahe", "kaisan",
    "thik", "holi", "chhath", "maai", "babu", "bhaiya", "ekdam", "jaisan",
    "aisan", "okar", "ekar", "deli", "gail", "ail", "kail", "achhi", "chhi"
}


def analyze_code_switch(text: str, model=None) -> Dict[str, Any]:
    """
    Detects token-level script mixing, Hinglish / Bhojpuri-English code-switching,
    and Code-Mixing Index (CMI).
    """
    tokens = re.findall(r"[\w\u0900-\u097F]+", text)
    if not tokens:
        return {"is_code_switched": False, "cmi": 0.0, "spans": []}

    spans = []
    counts = {"indic_roman": 0, "devanagari": 0, "english_or_other": 0}

    for tok in tokens:
        low = tok.lower()
        if re.search(r"[\u0900-\u097F]", tok):
            tag = "DEVANAGARI"
            counts["devanagari"] += 1
        elif low in HINDI_ROMAN_MARKERS or low in BHOJPURI_MAITHILI_MARKERS:
            tag = "INDIC_ROMAN"
            counts["indic_roman"] += 1
        else:
            tag = "LATIN_EN"
            counts["english_or_other"] += 1
        spans.append({"token": tok, "tag": tag})

    total = len(tokens)
    dominant = max(counts.values())
    cmi = round(1.0 - (dominant / total), 4)
    active_buckets = sum(1 for v in counts.values() if v > 0)
    is_cs = active_buckets >= 2 and cmi >= 0.15

    res = {
        "is_code_switched": is_cs,
        "code_mixing_index": cmi,
        "token_distribution": counts,
        "spans": spans,
    }
    if model is not None:
        res["sentence_prediction"] = model.predict_with_confidence([text])[0]
    return res
