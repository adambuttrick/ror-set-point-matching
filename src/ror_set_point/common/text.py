"""Text rules that every step uses: string normalization for equality checks, name/acronym matching, and script."""
import re
import unicodedata

# Scripts where institution and department names commonly appear without spaces between words:
# Han, kana, Hangul, Thai, Lao, Khmer and Burmese.
_SPACE_FREE = re.compile(
    r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af"
    r"\u0e00-\u0e7f\u0e80-\u0eff\u1780-\u17ff\u1000-\u109f]"
)


def normalize(s):
    """NFKC, casefold, and every run of non-word characters as one space. Two strings are "equal" when their
    normalized forms are equal."""
    return " ".join(re.sub(r"[^\w]+", " ", unicodedata.normalize("NFKC", s).casefold()).split())


def text_key(s):
    """Key for string-equality checks. Equal to normalize(s) when non-empty; for punctuation-only strings whose
    normalized form is empty, keeps the stripped text behind a NUL sentinel so distinct symbols do not collide."""
    n = normalize(s)
    if n:
        return n
    stripped = unicodedata.normalize("NFKC", s).strip()
    return f"\0{stripped}" if stripped else ""


def normalize_name(s):
    """NFKC, casefold, keeping Unicode letters, numbers and combining marks (so Thai, Lao, Khmer and Burmese vowels
    and tone marks stay attached to their base characters), collapsing all other runs to one space."""
    folded = unicodedata.normalize("NFKC", s).casefold()
    kept = "".join(c if unicodedata.category(c)[0] in ("L", "N", "M") else " " for c in folded)
    return " ".join(kept.split())


def is_non_latin(s):
    """True when fewer than half of the letters of s are Latin letters."""
    letters = [c for c in s if c.isalpha()]
    return bool(letters) and sum("LATIN" in unicodedata.name(c, "") for c in letters) / len(letters) < 0.5


def script(s):
    return "non-Latin" if is_non_latin(s) else "Latin"


def has_space_free_script(s):
    """True when s holds characters of a script that commonly writes words without spaces (Han, kana, Hangul,
    Thai, Lao, Khmer or Burmese)."""
    return bool(_SPACE_FREE.search(s))


def name_length(n):
    """Length of a normalized name excluding spaces."""
    return len(n.replace(" ", ""))


def name_spans(norm_s, name):
    """All (start, end) spans where normalized name occurs in norm_s. Space-free edges match without spaces; other
    edges require start/end of string or a space."""
    if not name:
        return []
    need_left = not has_space_free_script(name[0])
    need_right = not has_space_free_script(name[-1])
    spans, at, n = [], 0, len(norm_s)
    while True:
        i = norm_s.find(name, at)
        if i < 0:
            return spans
        j = i + len(name)
        if (not need_left or i == 0 or norm_s[i - 1] == " ") and (not need_right or j == n or norm_s[j] == " "):
            spans.append((i, j))
        at = i + 1


def contains_name(padded, norm_s, name):
    """True when the normalized name occurs in norm_s with script-appropriate boundaries."""
    return bool(name_spans(norm_s, name))


def contains_acronym(s, acr):
    """True when acronym acr occurs as a whole case-sensitive token in s. ASCII edges bound on ASCII alphanumerics so
    acronyms adjacent to CJK/Hangul (such as 'KAIST전산학부') still match."""
    if not acr:
        return False
    left = r"(?<![A-Za-z0-9])" if acr[0].isascii() else r"(?<!\w)"
    right = r"(?![A-Za-z0-9])" if acr[-1].isascii() else r"(?!\w)"
    return bool(re.search(left + re.escape(acr) + right, s))
