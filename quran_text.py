"""Unchanged Arabic normalization and canonical display token helpers."""
import re
import unicodedata

def normalize_arabic(text):
    """Normalize comparison text without granting it canonical display authority.
    
    Matching uses this form; rendered Quran is selected separately from verified
    reference words so normalization does not become invented spoken content."""
    text = str(text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    text = text.replace("ـ", "")
    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ٱ", "ا").replace("ى", "ي").replace("ة", "ه")
    text = re.sub(r"[^\u0600-\u06FF\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def contains_basmala(text):
    normalized = normalize_arabic(text)
    basmala_full = normalize_arabic("بسم الله الرحمن الرحيم")
    basmala_alt = normalize_arabic("بسم الله الرحمان الرحيم")
    return basmala_full in normalized or basmala_alt in normalized


def get_basmala_display():
    return "بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ"


def strip_post_basmala_overlap(text):
    normalized = normalize_arabic(text)
    if not normalized:
        return "", False, None

    # Longest / most specific prefixes first.  The short "بس" variant is
    # included because FastConformer has produced "بس الرحمن الرحيم" from an
    # overlapped tail of the basmala in real tests.
    raw_prefixes = [
        "بسم الله الرحمن الرحيم",
        "بسم الرحمن الرحيم",
        "بس الرحمن الرحيم",
        "الله الرحمن الرحيم",
        "الرحمن الرحيم",
        "الرحيم",
    ]

    prefixes = sorted(
        (normalize_arabic(prefix) for prefix in raw_prefixes),
        key=lambda value: len(value.split()),
        reverse=True,
    )

    for prefix in prefixes:
        if normalized == prefix:
            return "", True, prefix
        if normalized.startswith(prefix + " "):
            remainder = normalized[len(prefix):].strip()
            return remainder, True, prefix

    return str(text).strip(), False, None


def split_quran_display_words(text):
    """Split reference display text for word indexing while respecting Quran marks.
    
    These tokens define display positions, not acoustic timestamps or evidence
    that a missing word was recited."""
    display_words = []
    leading_marks = []

    for token in str(text).strip().split():
        normalized_token = normalize_arabic(token)
        has_letter = any(
            unicodedata.category(character).startswith("L")
            for character in normalized_token
        )

        if has_letter:
            if leading_marks:
                token = " ".join(leading_marks + [token])
                leading_marks = []
            display_words.append(token)
        elif display_words:
            display_words[-1] = f"{display_words[-1]} {token}"
        else:
            leading_marks.append(token)

    return display_words


def clean_text_for_quran_word_index(text, surah, ayah):
    original_text = str(text).strip()
    if surah == 1 and ayah == 1:
        return original_text
    if ayah != 1:
        return original_text

    normalized_text = normalize_arabic(original_text)
    normalized_basmala = normalize_arabic("بسم الله الرحمن الرحيم")

    if normalized_text.startswith(normalized_basmala):
        original_words = original_text.split()
        return " ".join(original_words[4:]).strip()

    return original_text
