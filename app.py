from flask import Flask, request, jsonify
import joblib
from scipy.sparse import hstack
import spacy

model = joblib.load("sentiment_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

nlp = spacy.load("en_core_web_sm")

app = Flask(__name__)

def extract_pos_features(text):
    doc = nlp(text)
    num_nouns = sum(1 for token in doc if token.pos_ == "NOUN")
    num_verbs = sum(1 for token in doc if token.pos_ == "VERB")
    num_adjs = sum(1 for token in doc if token.pos_ == "ADJ")
    return [num_nouns, num_verbs, num_adjs]

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    tweet = data.get("tweet", "")


    X_tfidf = tfidf.transform([tweet])

    X_numeric = [extract_pos_features(tweet)]

    X_combined = hstack([X_tfidf, X_numeric])

    pred = model.predict(X_combined)[0]

    return jsonify({"tweet": tweet, "prediction": pred})

if __name__ == "__main__":
    app.run(debug=True)
