from sklearn.feature_extraction.text import TfidfVectorizer
from utils.preprocessor import tokenize_words, clean_text

class ArticleVectorizer:
    def __init__(self,):
        self.vectorizer = TfidfVectorizer(
            preprocessor=clean_text,
            tokenizer=tokenize_words
        )

    def fit_transform(self, documents):
        return self.vectorizer.fit_transform(documents)

    def transform(self, documents):
        return self.vectorizer.transform(documents)

    def get_feature_names(self):
        return self.vectorizer.get_feature_names_out()

class TfIdf_KeyphraseExtractor:
    def __init__(self) -> None:
        pass

    