import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Mini dummy dataset
texts = [
    "India launches new satellite",
    "Trump says Covid cure discovered",
    "Scientists report real research",
    "Click here and win iPhone today",
    "India launches new communication satellite for remote areas",
    "Government announces new policy to support small farmers",
    "World Health Organization releases global health report",
    "Scientists discover new species in the Amazon rainforest",
    "ISRO successfully tests reusable launch vehicle",
    "New rainfall forecast issued for the coming week",
    "Education ministry introduces scholarship scheme for students",
    "Metro rail network expanded to suburban areas",
    "Indian economy expected to grow at steady rate next year",
    "Supreme Court introduces new rules to speed up hearings",
    "The Indian Space Research Organisation successfully launched a new communication satellite into orbit today."

    # Fake-style / suspicious
    "Click here and win a free laptop instantly",
    "Breaking secret cure for cancer finally revealed",
    "Earn 50,000 rupees per day from home click now",
    "Alien spaceship seen landing in North India last night",
    "Shocking! Scientists hide truth about vaccines",
    "Breaking news: Time travel machine discovered in Japan",
    "Celebrity admits government controls weather",
    "Covid vaccine contains microchips claim experts",
    "Scientists confirm Earth is actually flat",
    "Government offers free iPhone to all citizens click now"
]

labels = [0, 1, 0, 1]   # 0 = real, 1 = fake

tfidf = TfidfVectorizer(max_features=500)
X = tfidf.fit_transform(texts)

model = LogisticRegression()
model.fit(X, labels)

with open("model.pkl","wb") as f:
    pickle.dump(model,f)

with open("tfidf.pkl","wb") as f:
    pickle.dump(tfidf,f)

print("Dummy model created successfully!")
