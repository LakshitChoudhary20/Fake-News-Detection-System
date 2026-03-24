import re
import pickle
from flask import Flask, render_template, request
from nltk.stem import PorterStemmer

ps = PorterStemmer()
app = Flask(__name__)

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("tfidf.pkl", "rb") as f:
    tfidf = pickle.load(f)

def clean_text(text: str) -> str:
    text = str(text)
    text = re.sub(r'http\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    text = text.lower()
    tokens = [t for t in text.split() if len(t) > 2]
    stemmed = [ps.stem(t) for t in tokens]
    return " ".join(stemmed)

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    probability = None
    user_text = ""

    if request.method == "POST":
        user_text = request.form.get("news_text", "")
        cleaned = clean_text(user_text)
        vec = tfidf.transform([cleaned])
        pred = model.predict(vec)[0]
        try:
            proba = model.predict_proba(vec)[0][pred]
            probability = round(float(proba) * 100, 2)
        except:
            probability = None

        prediction = "Fake News" if pred == 1 else "Real News"

    return render_template("index.html",
                           prediction=prediction,
                           probability=probability,
                           user_text=user_text)

if __name__ == "__main__":
    app.run(debug=True)
