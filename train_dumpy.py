import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

texts = [
    "The Indian government launched a new satellite today",
    "ISRO successfully completes rocket test",
    "The World Health Organization released a new report on global health",
    "Government starts new scheme for farmers",

    "Click here to win free iPhone now",
    "Breaking secret cure for cancer revealed",
    "Covid vaccine contains microchips claim experts",
    "Shocking alien spaceship seen in India"
]

labels = [0,0,0,0,  1,1,1,1]

# TF-IDF
tfidf = TfidfVectorizer()
X = tfidf.fit_transform(texts)

# Model
model = LogisticRegression()
model.fit(X, labels)

# Save files
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("tfidf.pkl", "wb") as f:
    pickle.dump(tfidf, f)

print("Training complete! Files generated successfully.")
