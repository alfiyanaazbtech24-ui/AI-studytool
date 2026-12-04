"""NLP pipeline: cleaning, sentence segmentation, keywords, entities, definitions, summary.

Already have your own summarizer / keyword extractor? Replace summarize() and
extract_keywords() below (keep the signatures) and everything else keeps working.
English gets the full pipeline. Hindi and Kannada get Unicode-aware tokenizing,
keywords by frequency and an extractive summary.
"""
import math
import os
import re
import unicodedata
from collections import Counter

STOP_EN = set("""a about above after again all also am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have having he her
here hers him his how i if in into is it its itself just me more most my no nor not now of off on once only or other
our out over own same she should so some such than that the their theirs them then there these they this those
through to too under until up very was we were what when where which while who whom why will with would you your
yours using used use many like one two may often called known way well get also thus however therefore""".split())
STOP_HI = set("""है हैं का की के में और से को पर यह वह एक कि तो भी ही था थे थी हो नहीं कर किया जो इस उस लिए तक या कुछ
बहुत तथा जैसे इसके उसके करते करता होता होते रहा रहे गया गए""".split())
STOP_KN = set("""ಮತ್ತು ಈ ಆ ಒಂದು ಇದು ಅದು ಎಂದು ಆದರೆ ಅವರು ನಾನು ಇದೆ ಇವೆ ಹಾಗೂ ಕೂಡ ಅಥವಾ ಯಾವ ಇಲ್ಲ ಅವು ಇದರ ಅದರ ಎಂಬ ಆಗಿ ಮೂಲಕ""".split())

SENT_SPLIT = re.compile(r"(?<=[.!?।॥])\s+|\n+")


def detect_language(text):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "en"
    hi = sum(1 for c in letters if "\u0900" <= c <= "\u097f")
    kn = sum(1 for c in letters if "\u0c80" <= c <= "\u0cff")
    if hi / len(letters) > 0.3:
        return "hi"
    if kn / len(letters) > 0.3:
        return "kn"
    return "en"


def stopwords_for(lang):
    return {"hi": STOP_HI, "kn": STOP_KN}.get(lang, STOP_EN)


def tokenize(text):
    """Word tokens. Keeps Indic vowel signs (combining marks) so Hindi/Kannada words are not cut apart."""
    out, cur = [], []
    for ch in text:
        if ch.isalnum() or unicodedata.category(ch) in ("Mn", "Mc") or ch in "\u200c\u200d" or (ch in "'’" and cur):
            cur.append(ch)
        elif cur:
            out.append("".join(cur))
            cur = []
    if cur:
        out.append("".join(cur))
    return [t.strip("'’") for t in out if t.strip("'’")]


def sentences(text):
    return [s.strip() for s in SENT_SPLIT.split(text) if len(tokenize(s)) >= 3]


def clean_text(text):
    return re.sub(r"[ \t]+", " ", text.replace("\r", "")).strip()


# ---------------------------------------------------------------- keywords
def _rake(text, stop, top_n):
    phrases = []
    for s in sentences(text):
        cur = []
        for w in tokenize(s):
            lw = w.lower()
            if lw in stop or lw.isdigit() or (len(lw) < 3 and not w.isupper()):
                if cur:
                    phrases.append(cur)
                    cur = []
            else:
                cur.append(w)
        if cur:
            phrases.append(cur)
    phrases = [p for p in phrases if len(p) <= 3]
    freq, deg = Counter(), Counter()
    for p in phrases:
        for w in p:
            freq[w.lower()] += 1
            deg[w.lower()] += len(p)
    scores, surface, seen = {}, {}, Counter()
    for p in phrases:
        key = " ".join(w.lower() for w in p)
        seen[key] += 1
        surface.setdefault(key, " ".join(w if w.isupper() else w.lower() for w in p))
        scores[key] = sum(deg[w.lower()] / freq[w.lower()] * (1 + math.log(freq[w.lower()])) for w in p) / math.sqrt(len(p))
    ranked = sorted(scores, key=lambda k: (scores[k] * (1 + math.log(seen[k])), seen[k]), reverse=True)
    return [surface[k] for k in ranked[:top_n]]


def _frequent_words(text, stop, top_n):
    counts = Counter(w.lower() for w in tokenize(text)
                     if w.lower() not in stop and not w.isdigit() and len(w) >= 3)
    return [w for w, _ in sorted(counts.items(), key=lambda kv: (-kv[1], -len(kv[0])))[:top_n]]


def extract_keywords(text, lang="en", top_n=10):
    stop = stopwords_for(lang)
    out = _rake(text, stop, top_n) if lang == "en" else []
    if len(out) < 5:
        for w in _frequent_words(text, stop, top_n):
            if w not in out:
                out.append(w)
    return out[:top_n]


# ---------------------------------------------------------------- entities / definitions
def extract_entities(text, top_n=8):
    """Light named-entity pass: capitalised names and acronyms. Swap in spaCy for production NER."""
    found = Counter()
    for s in sentences(text):
        for m in re.finditer(r"\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*|[A-Z]{2,})\b", s):
            name = m.group(1)
            single = " " not in name
            if m.start() == 0 and single and not name.isupper():
                continue
            if name.lower() in STOP_EN:
                continue
            found[name] += 1
    return [n for n, _ in found.most_common(top_n)]


_DEF_RE = re.compile(
    r"^(?:an?\s+|the\s+)?(?P<term>[A-Za-z][\w\-/() ]{1,60}?)\s+"
    r"(?:(?:is|are)\s+(?:an?|the)|means|refers to|(?:is|are|can be) defined as|is known as)\s+"
    r"(?P<d>.{15,})$", re.I)
_COLON_RE = re.compile(r"^(?P<term>[^:]{2,40}):\s+(?P<d>.{15,})$")
_BAD_FIRST = {"it", "this", "that", "these", "those", "they", "there", "he", "she", "we", "which", "what", "who", "i", "you"}


def extract_definitions(text, limit=8):
    out, seen = [], set()
    for s in sentences(text):
        m = _DEF_RE.match(s) or _COLON_RE.match(s)
        if not m:
            continue
        term = m.group("term").strip()
        words = term.split()
        if len(words) > 6 or words[0].lower() in _BAD_FIRST or term.lower() in seen:
            continue
        d = m.group("d").strip().rstrip(".")
        seen.add(term.lower())
        out.append({"term": term, "definition": d[0].upper() + d[1:]})
        if len(out) >= limit:
            break
    return out


# ---------------------------------------------------------------- summary
_bart = None


def _abstractive(text):
    """Optional transformer summary (BART). Enable with USE_TRANSFORMERS=1."""
    global _bart
    from transformers import pipeline
    if _bart is None:
        _bart = pipeline("summarization", model=os.getenv("SUMMARY_MODEL", "facebook/bart-large-cnn"))
    words = text.split()
    chunks = [" ".join(words[i:i + 600]) for i in range(0, len(words), 600)]
    out = []
    for c in chunks:
        if len(c.split()) > 40:
            out += sentences(_bart(c, max_length=130, min_length=30, do_sample=False)[0]["summary_text"])
    return out


def summarize(text, lang="en", max_sentences=None):
    """Returns a list of summary sentences."""
    if lang == "en" and os.getenv("USE_TRANSFORMERS") == "1":
        try:
            res = _abstractive(text)
            if res:
                return res
        except Exception:
            pass  # fall back to the extractive summary
    sents = sentences(text)
    if len(sents) <= 3:
        return sents
    stop = stopwords_for(lang)
    freq = Counter(w.lower() for w in tokenize(text) if w.lower() not in stop and not w.isdigit())
    top = max(freq.values()) if freq else 1
    scored = []
    for i, s in enumerate(sents):
        toks = [w.lower() for w in tokenize(s) if w.lower() not in stop]
        if not toks:
            continue
        score = sum(freq[t] / top for t in toks) / (len(toks) ** 0.6)
        scored.append((score * (1.2 if i == 0 else 1.0), i))
    k = max_sentences or min(6, max(3, len(sents) // 5))
    keep = sorted(i for _, i in sorted(scored, reverse=True)[:k])
    return [sents[i] for i in keep]


# ---------------------------------------------------------------- entry point
def analyze(text, language="auto"):
    text = clean_text(text)
    lang = language if language in ("en", "hi", "kn") else detect_language(text)
    return {
        "transcript": text,
        "language": lang,
        "summary": summarize(text, lang),
        "keywords": extract_keywords(text, lang),
        "entities": extract_entities(text) if lang == "en" else [],
        "definitions": extract_definitions(text) if lang == "en" else [],
    }
