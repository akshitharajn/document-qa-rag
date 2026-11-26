"""Small text helpers shared by retrieval, answering and verification."""
import re

_TOKEN = re.compile(r"[a-z0-9][a-z0-9+#.\-@$:]*")

STOPWORDS = frozenset(
    "a an the is are was were be been do does did can could should would will may must i me my we our you your "
    "it its of to in on at for from by with and or not no any how what when where which who whom why that this "
    "these those there their they them than then as if so up out about into over per each every".split()
)


def tokenize(s: str) -> list[str]:
    toks = (t.strip(".-:") for t in _TOKEN.findall(s.lower()))
    return [t for t in toks if t]


def _stem(t: str) -> str:
    return t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t


def content_tokens(s: str) -> list[str]:
    """Tokens that carry meaning: no stopwords, hyphen-split, crude plural stemming."""
    out = []
    for t in tokenize(s.replace("-", " ")):
        if t not in STOPWORDS:
            out.append(_stem(t))
    return out


def normalize(s: str) -> str:
    return " ".join(s.lower().split())
