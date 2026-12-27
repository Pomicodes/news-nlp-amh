import re


def clean_text(text: str) -> str:
    text = re.sub(r"[።፣፤፥፦፧፨]", " ", text)
    text = re.sub(r"""[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~]""", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def tokenize_by_sentences(text: str) -> list[str]:
    sentences = re.split(r"[።!?]", text)
    return [s.strip() for s in sentences if s.strip()]