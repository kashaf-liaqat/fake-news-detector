import re

# removes datelines like "WASHINGTON (Reuters) -" from the start of an article
_DATELINE = re.compile(r"^.{0,120}?\(Reuters\)\s*[-–—]?\s*")


def strip_dateline(text: str) -> str:
    return _DATELINE.sub("", text, count=1)


def clean_text(t: str) -> str:
    t = t.lower()
    t = re.sub(r"http\S+|www\.\S+", " ", t)      # URLs
    t = re.sub(r"pic\.twitter\.com\S+", " ", t)  # embedded tweet images
    t = re.sub(r"@\w+", " ", t)                  # @handles
    t = re.sub(r"reuters", " ", t)               # leftover mentions
    t = re.sub(r"[^a-z\s]", " ", t)              # letters only
    t = re.sub(r"\s+", " ", t).strip()
    return t