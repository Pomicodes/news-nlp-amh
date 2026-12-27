import re


def clean_text(text: str) -> str:
    text = re.sub(r"[።፣፤፥፦፧፨]", " ", text)
    text = re.sub(r"""[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~]""", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def segment_sentences(text: str) -> list[str]:
    sentences = re.split(r"[።!?]+", text)
    return [sentence.strip() for sentence in sentences if sentence.strip()]

def tokenize_words(text:str) -> list[str]:
    text = clean_text(text)
    return text.split()

def clean_dataset(dataset:list[dict]) -> list[dict]:
    # check if an entry is repeated
    # check if either contains a text but not summary and vice versa or neither
    seen = set()
    docs = []
    for document in dataset:
        key = (document["text"], document["summary"])
        if key in seen:
            continue
        if document["text"] == "" or document["summary"] == "":
            continue

        seen.add(key)
        docs.append(document)
    return docs
            
    