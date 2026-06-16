from flask import Flask, request, jsonify, render_template
from transformers import pipeline
import re

app = Flask(__name__)

# Better model (more accurate for general text)
sentiment = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-roberta-base-sentiment"
)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/analyze", methods=["POST"])
def analyze():
    try:
        data = request.json
        text = data.get("text", "").strip()

        # ✅ Input validation
        if not text:
            return jsonify({"error": "Text cannot be empty"})

        if not re.search("[a-zA-Z]", text):
            return jsonify({"error": "Enter meaningful English text"})

        # ✅ Get prediction
        result = sentiment(text)[0]

        label = result['label']
        score = result['score']

        # ✅ Convert labels to user-friendly format
        if label == "LABEL_0":
            final_sentiment = "NEGATIVE"
        elif label == "LABEL_1":
            final_sentiment = "NEUTRAL"
        else:
            final_sentiment = "POSITIVE"

        return jsonify({
            "text": text,
            "sentiment": final_sentiment,
            "confidence": round(score, 3)
        })

    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(debug=True)