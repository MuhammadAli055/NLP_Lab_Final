import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

for path, name in [("tokenizers/punkt_tab", "punkt_tab"),
                   ("corpora/stopwords", "stopwords"),
                   ("corpora/wordnet", "wordnet")]:
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(name, quiet=True)

STOP_WORDS = set(stopwords.words("english")) - {"not", "no", "never", "nor"}
lemmatizer = WordNetLemmatizer()


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+|@\w+|\d+", " ", text)
    text = re.sub(r"n['’]t\b", " not", text)
    text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = word_tokenize(text)
    return " ".join(lemmatizer.lemmatize(t) for t in tokens if t not in STOP_WORDS and len(t) > 1)
