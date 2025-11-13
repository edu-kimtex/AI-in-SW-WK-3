import spacy
from textblob import TextBlob

# Load small English model
nlp = spacy.load("en_core_web_sm")

# Sample Amazon review text
text = "I love my new Apple iPhone 14 Pro! But the charger is not included."

# Named Entity Recognition
doc = nlp(text)
print("Named Entities:")
for ent in doc.ents:
    print(ent.text, "-", ent.label_)

# Sentiment analysis (rule-based using TextBlob)
sentiment = TextBlob(text).sentiment.polarity
print("Sentiment:", "Positive" if sentiment>0 else "Negative" if sentiment<0 else "Neutral")
