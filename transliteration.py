import json
import re
import urllib.error
import urllib.request

import nltk
from aksharamukha import transliterate as akshara
from g2p_en import G2p

try:
    import ollama as _ollama_sdk
except ImportError:
    _ollama_sdk = None

OLLAMA_HOST = "http://localhost:11434"
OLLAMA_MODEL = "gemma4:e4b"

_NLTK_READY = False
_G2P_INSTANCE = None

VOWEL_MATRAS = {
    "AA": ("आ", "ा"),
    "AE": ("ऐ", "ै"),
    "AH": ("अ", ""),
    "AO": ("ऑ", "ॉ"),
    "AW": ("आउ", "ाउ"),
    "AY": ("आई", "ाई"),
    "EH": ("ए", "े"),
    "ER": ("अर", "र"),
    "EY": ("ए", "े"),
    "IH": ("इ", "ि"),
    "IY": ("ई", "ी"),
    "OW": ("ओ", "ो"),
    "OY": ("ऑय", "ॉय"),
    "UH": ("उ", "ु"),
    "UW": ("ऊ", "ू"),
}

CONSONANTS = {
    "B": "ब", "CH": "च", "D": "ड", "DH": "द", "F": "फ", "G": "ग",
    "HH": "ह", "JH": "ज", "K": "क", "L": "ल", "M": "म", "N": "न",
    "NG": "ंग", "P": "प", "R": "र", "S": "स", "SH": "श", "T": "ट",
    "TH": "थ", "V": "व", "W": "व", "Y": "य", "Z": "ज़", "ZH": "झ",
}


def _ensure_g2p() -> G2p:
    global _NLTK_READY, _G2P_INSTANCE
    if not _NLTK_READY:
        for resource in (
            "cmudict",
            "averaged_perceptron_tagger",
            "averaged_perceptron_tagger_eng",
        ):
            try:
                nltk.data.find(
                    f"corpora/{resource}"
                    if resource == "cmudict"
                    else f"taggers/{resource}"
                )
            except LookupError:
                nltk.download(resource, quiet=True)
        _NLTK_READY = True

    if _G2P_INSTANCE is None:
        _G2P_INSTANCE = G2p()
    return _G2P_INSTANCE


def _has_latin_text(text: str) -> bool:
    return bool(re.search(r"[A-Za-z]", text))


def _phonemes_to_devanagari(phonemes: list[str]) -> str:
    out = []
    prev_is_consonant = False

    for ph in phonemes:
        clean = re.sub(r"\d", "", ph)
        if clean in CONSONANTS:
            if prev_is_consonant:
                out.append("्")
            out.append(CONSONANTS[clean])
            prev_is_consonant = True
        elif clean in VOWEL_MATRAS:
            indep, matra = VOWEL_MATRAS[clean]
            out.append(matra if prev_is_consonant else indep)
            prev_is_consonant = False

    return "".join(out)


def _simple_english_to_phonetic_devanagari(text: str) -> str:
    return _rule_convert(text, "english")


def _simple_devanagari_to_roman(text: str) -> str:
    return akshara.process(
        "Devanagari",
        "ISO",
        text,
        pre_options=["RemoveSchwaHindi"],
    )


def _simple_roman_to_devanagari(text: str) -> str:
    return akshara.process("HK", "Devanagari", text)


def _call_ollama_http(prompt: str, timeout: int = 20) -> str | None:
    url = f"{OLLAMA_HOST.rstrip('/')}/api/generate"
    payload = json.dumps({
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "think": False,
        "options": {"temperature": 0.0},
    }).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            out = (data.get("response") or "").strip()
            return out or None
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None


def _call_ollama(prompt: str) -> str | None:
    if _ollama_sdk is not None:
        try:
            client = _ollama_sdk.Client(host=OLLAMA_HOST)
            response = client.generate(
                model=OLLAMA_MODEL,
                prompt=prompt,
                stream=False,
                think=False,
                options={"temperature": 0.0},
            )
            text = getattr(response, "response", None)
            if text is None and isinstance(response, dict):
                text = response.get("response")
            cleaned = (text or "").strip()
            if cleaned:
                return cleaned
        except TypeError:
            # Older ollama SDK versions without `think` kwarg fall back to HTTP payload
            return _call_ollama_http(prompt)
        except Exception:
            return None

    return _call_ollama_http(prompt)


def english_to_phonetic_devanagari(
    ref_text: str,
    mode: str = "simple",
) -> str:
    """Convert English reference text to phonetic Devanagari ('simple' or 'llm')."""
    cleaned = ref_text.strip()
    if not cleaned or not _has_latin_text(cleaned):
        return cleaned

    mode = (mode or "simple").strip().lower()
    if mode == "llm":
        prompt = (
            "Convert the following English text into exact phonetic Devanagari script "
            "(how the English words are pronounced in Hindi script, NOT a Hindi translation). "
            "Keep punctuation natural (use । for periods). Output ONLY the Devanagari text.\n\n"
            f"Text: {cleaned}"
        )
        llm_out = _call_ollama(prompt)
        if llm_out and not _has_latin_text(llm_out):
            return llm_out
        print("Ollama unavailable or returned Latin text; falling back to 'simple'.")

    return _rule_convert(cleaned, "english")


def devanagari_to_roman(text: str, mode: str = "simple") -> str:
    mode = (mode or "simple").strip().lower()
    if mode == "llm":
        prompt = (
            "Transliterate the following Devanagari text into clean, readable Roman script "
            "(phonetic spelling, NOT a translation). Output ONLY the transliterated text.\n\n"
            f"Text: {text}"
        )
        llm_out = _call_ollama(prompt)
        if llm_out:
            return llm_out
    return _simple_devanagari_to_roman(text)


def roman_to_devanagari(text: str, mode: str = "simple") -> str:
    mode = (mode or "simple").strip().lower()
    if mode == "llm":
        prompt = (
            "Convert the following Romanized Hindi text into natural Devanagari Hindi script "
            "(phonetic transliteration, NOT a translation). Output ONLY the Devanagari text.\n\n"
            f"Text: {text}"
        )
        llm_out = _call_ollama(prompt)
        if llm_out:
            return llm_out
    return _simple_roman_to_devanagari(text)


# ---------------------------------------------------------------------------
# Mixed text (English / Hinglish / Hindi) -> Devanagari for the TTS model
# ---------------------------------------------------------------------------
# Common Hinglish words whose spelling the rule-based converter would get wrong.
_HINGLISH_WORDS = {
    "hai": "है", "hain": "हैं", "hoon": "हूँ", "ho": "हो", "tha": "था", "thi": "थी",
    "the": "थे", "main": "मैं", "mein": "में", "me": "में", "nahi": "नहीं", "nahin": "नहीं",
    "nhi": "नहीं", "kya": "क्या", "kyu": "क्यों", "kyun": "क्यों", "kyon": "क्यों",
    "kyunki": "क्योंकि", "aur": "और", "yeh": "यह", "ye": "ये", "woh": "वह", "wo": "वो",
    "vo": "वो", "mera": "मेरा", "meri": "मेरी", "mere": "मेरे", "tera": "तेरा",
    "teri": "तेरी", "tere": "तेरे", "tumhara": "तुम्हारा", "tumhari": "तुम्हारी",
    "tumhare": "तुम्हारे", "hamara": "हमारा", "hamari": "हमारी", "hamare": "हमारे",
    "apna": "अपना", "apni": "अपनी", "apne": "अपने", "tum": "तुम", "hum": "हम",
    "aap": "आप", "mujhe": "मुझे", "tujhe": "तुझे", "humein": "हमें", "hamein": "हमें",
    "unhe": "उन्हें", "inhe": "इन्हें", "usko": "उसको", "isko": "इसको", "unko": "उनको",
    "inko": "इनको", "ka": "का", "ki": "की", "ke": "के", "ko": "को", "se": "से",
    "par": "पर", "pe": "पे", "bhi": "भी", "hi": "ही", "toh": "तो", "to": "तो",
    "kuch": "कुछ", "koi": "कोई", "kaun": "कौन", "kab": "कब", "kahan": "कहाँ",
    "kahaan": "कहाँ", "kaise": "कैसे", "kaisa": "कैसा", "kaisi": "कैसी",
    "kitna": "कितना", "kitni": "कितनी", "kitne": "कितने", "bahut": "बहुत",
    "bohot": "बहुत", "bhot": "बहुत", "accha": "अच्छा", "achha": "अच्छा", "acha": "अच्छा",
    "theek": "ठीक", "thik": "ठीक", "abhi": "अभी", "jab": "जब", "tab": "तब",
    "agar": "अगर", "lekin": "लेकिन", "magar": "मगर", "phir": "फिर", "fir": "फिर",
    "sirf": "सिर्फ़", "bilkul": "बिल्कुल", "zaroor": "ज़रूर", "zarur": "ज़रूर",
    "dost": "दोस्त", "pyaar": "प्यार", "pyar": "प्यार", "zindagi": "ज़िंदगी",
    "duniya": "दुनिया", "log": "लोग", "ghar": "घर", "kaam": "काम", "paisa": "पैसा",
    "paise": "पैसे", "bhai": "भाई", "behen": "बहन", "bahan": "बहन", "didi": "दीदी",
    "namaste": "नमस्ते", "dhanyavaad": "धन्यवाद", "dhanyawad": "धन्यवाद",
    "shukriya": "शुक्रिया", "kripya": "कृपया", "chahiye": "चाहिए", "raha": "रहा",
    "rahi": "रही", "rahe": "रहे", "gaya": "गया", "gayi": "गई", "gai": "गई",
    "gaye": "गए", "kiya": "किया", "kiye": "किए", "karna": "करना", "karo": "करो",
    "karke": "करके", "karte": "करते", "karta": "करता", "karti": "करती",
    "sakta": "सकता", "sakti": "सकती", "sakte": "सकते", "liye": "लिए", "wala": "वाला",
    "wali": "वाली", "wale": "वाले", "hota": "होता", "hoti": "होती", "hote": "होते",
    "hua": "हुआ", "hui": "हुई", "hue": "हुए", "kal": "कल", "aaj": "आज", "sab": "सब",
    "sabhi": "सभी", "ek": "एक", "teen": "तीन", "mat": "मत", "ji": "जी", "haan": "हाँ",
    "han": "हाँ", "na": "ना", "samajh": "समझ", "bolo": "बोलो", "chalo": "चलो",
    "dekho": "देखो", "suno": "सुनो", "batao": "बताओ", "aao": "आओ",
}
# Words that are also common English words: converted, but not used to detect Hinglish.
_HINGLISH_AMBIGUOUS = {"the", "me", "main", "to", "hi", "par", "tab", "mat", "na", "ji",
                       "ho", "pe", "han", "fir", "ek"}
_HINGLISH_MARKERS = set(_HINGLISH_WORDS) - _HINGLISH_AMBIGUOUS

_H_VOWELS = {  # roman -> (independent letter, matra)
    "aa": ("आ", "ा"), "ee": ("ई", "ी"), "ii": ("ई", "ी"), "oo": ("ऊ", "ू"),
    "uu": ("ऊ", "ू"), "ai": ("ऐ", "ै"), "au": ("औ", "ौ"),
    "a": ("अ", ""), "i": ("इ", "ि"), "u": ("उ", "ु"), "e": ("ए", "े"), "o": ("ओ", "ो"),
}
_H_CONS = {
    "cch": "च्छ", "chh": "छ", "ksh": "क्ष",
    "kh": "ख", "gh": "घ", "ch": "च", "jh": "झ", "th": "थ", "dh": "ध", "ph": "फ",
    "bh": "भ", "sh": "श", "gy": "ज्ञ",
    "k": "क", "g": "ग", "c": "क", "j": "ज", "z": "ज़", "t": "त", "d": "द", "n": "न",
    "p": "प", "f": "फ़", "b": "ब", "m": "म", "y": "य", "r": "र", "l": "ल", "v": "व",
    "w": "व", "s": "स", "h": "ह", "q": "क़", "x": "क्स",
}


def _hinglish_tokens(word: str):
    tokens, i = [], 0
    while i < len(word):
        for size in (3, 2, 1):
            piece = word[i:i + size]
            if len(piece) == size and size <= 2 and piece in _H_VOWELS:
                tokens.append(("V", piece)); break
            if len(piece) == size and piece in _H_CONS:
                tokens.append(("C", piece)); break
        else:
            piece = word[i]
            tokens.append(("O", piece))   # apostrophe, stray symbol
            size = 1
        i += size
    return tokens


def _needs_halant(prev: str, cur: str) -> bool:
    return (cur in ("y", "r", "v", "w") or prev == cur
            or (prev == "s" and cur in ("t", "k", "p", "n", "m")))


def _hinglish_rule(word: str) -> str:
    """Approximate romanized-Hindi -> Devanagari (final 'a' = ा, medial 'a' is silent)."""
    tokens = [t for t in _hinglish_tokens(word) if t[0] != "O" or t[1] not in "'"]
    out, prev_c, prev_rom = [], False, ""
    for i, (kind, rom) in enumerate(tokens):
        prv = tokens[i - 1] if i else None
        nxt = tokens[i + 1] if i + 1 < len(tokens) else None
        final = i == len(tokens) - 1
        if kind == "C":
            if (rom in ("n", "m") and prv and prv[0] == "V" and nxt and nxt[0] == "C"
                    and nxt[1] not in ("y", "v", "w", "n", "m", "h", "r", "l")):
                out.append("ं"); prev_c = False
                continue
            if prev_c and _needs_halant(prev_rom, rom):
                out.append("्")
            out.append(_H_CONS[rom]); prev_c, prev_rom = True, rom
        elif kind == "V":
            indep, matra = _H_VOWELS[rom]
            if prev_c:
                if rom == "a":
                    out.append("ा" if final else "")
                elif final and rom == "i":
                    out.append("ी")
                else:
                    out.append(matra)
            else:
                out.append("आ" if (rom == "a" and final and prv) else indep)
            prev_c = False
        else:
            out.append(rom); prev_c = False
    return "".join(out)


def _is_english_word(w: str) -> bool:
    return len(w) > 3 and w not in _HINGLISH_WORDS and w in _ensure_g2p().cmu


def _english_word(word: str) -> str:
    return _phonemes_to_devanagari(_ensure_g2p()(word)) or word


def _convert_word(word: str, lang: str) -> str:
    if lang == "english":
        return _english_word(word)
    w = word.lower().strip("'")
    if w in _HINGLISH_WORDS:
        return _HINGLISH_WORDS[w]
    if _is_english_word(w):          # English word inside a Hinglish sentence
        return _english_word(word)
    return _hinglish_rule(w)


def _guess_lang(sentence: str) -> str:
    words = [w.lower() for w in re.findall(r"[A-Za-z']+", sentence)]
    hits = sum(w in _HINGLISH_MARKERS for w in words)
    return "hinglish" if hits and hits / len(words) >= 0.15 else "english"


_TOKEN_RE = re.compile(r"[\u0900-\u097F]+|[A-Za-z][A-Za-z']*|\d+(?:[.,]\d+)*|\s+|.", re.S)
_SPLIT_RE = re.compile(r"((?<=[.!?।])\s+|\n+)")


def _convert_piece(piece: str, lang: str) -> str:
    tokens = _TOKEN_RE.findall(piece)
    out = []
    for i, tok in enumerate(tokens):
        if tok[0].isascii() and tok[0].isalpha():
            out.append(_convert_word(tok, lang))
        elif tok == "." and not any(t[0].isalnum() for t in tokens[i + 1:]):
            out.append("।")           # sentence-final full stop
        else:
            out.append(tok)           # Devanagari, digits, spaces, punctuation unchanged
    return "".join(out)


def _rule_convert(text: str, lang: str = "auto") -> str:
    """lang: 'english', 'hinglish' or 'auto' (decided per sentence)."""
    parts = _SPLIT_RE.split(text)
    out = []
    for index, part in enumerate(parts):
        if index % 2 or not _has_latin_text(part):
            out.append(part)
        else:
            out.append(_convert_piece(part, _guess_lang(part) if lang == "auto" else lang))
    return "".join(out)


def _llm_to_devanagari(text: str) -> str | None:
    prompt = (
        "Rewrite the following text entirely in Devanagari script, phonetically. "
        "English words must be written the way they sound (NOT translated). Romanized "
        "Hindi (Hinglish) words must become correct Hindi spelling. Text already in "
        "Devanagari stays unchanged. Keep numbers, use । for full stops. "
        "Output ONLY the converted text.\n\n"
        f"Text: {text}"
    )
    out = _call_ollama(prompt)
    return out if out and not _has_latin_text(out) else None


def text_to_devanagari(text: str, engine: str = "simple", lang: str = "auto") -> str:
    """Convert English / Hinglish words to Devanagari; Hindi text and digits are kept.

    engine: 'simple' (rules, offline) or 'llm' (Ollama, falls back to rules per chunk)
    lang:   'auto' (English vs Hinglish decided per sentence), 'english' or 'hinglish'
    """
    text = text or ""
    lang = (lang or "auto").strip().lower()
    if lang not in ("auto", "english", "hinglish"):
        lang = "auto"
    if not _has_latin_text(text):
        return text
    if (engine or "simple").strip().lower() != "llm":
        return _rule_convert(text, lang)

    out, chunk = [], ""
    pieces = _SPLIT_RE.split(text)
    pieces.append(None)
    for piece in pieces:
        if piece is None or (chunk and len(chunk) + len(piece) > 500):
            if _has_latin_text(chunk):
                tail = chunk[len(chunk.rstrip()):]
                chunk = (_llm_to_devanagari(chunk.strip())
                         or _rule_convert(chunk.rstrip(), lang)) + tail
            out.append(chunk)
            chunk = ""
        if piece:
            chunk += piece
    return "".join(out)
