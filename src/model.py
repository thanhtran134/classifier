from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer

def build_model(config):

    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                max_features=config["model"]["max_features"],
                stop_words="english",
                lowercase=True
            )
        ),
        (
            "clf",
            LinearSVC(C=1.0)
        )
    ])

    return pipeline