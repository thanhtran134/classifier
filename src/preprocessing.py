import re
import string
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
#from sklearn.feature_extraction.text import TfidfVectorizer
# vectorizer = TfidfVectorizer(
#     lowercase=True,
#     stop_words="english",
#     max_features=10000 (keep top 10,000 features based on term frequency  or importance)
# )

STOP_WORDS = set(ENGLISH_STOP_WORDS)
def preprocess_text(text):
    # Convert to lowercase
    text = text.lower()
    
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Remove numbers
    text = re.sub(r'\d+', '', text)
    
    # 4. Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    # Remove stop words
    words = text.split()
    words = [word for word in words if word not in STOP_WORDS]
    
    return ' '.join(words)