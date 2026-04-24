from flask import Flask, request, jsonify

app = Flask(__name__)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    amount = data["amount"]

    # fake AI (باش نفهموك فقط)
    score = amount * 0.1

    return jsonify({
        "fraud_score": score,
        "fraud": score > 50
    })

app.run(host="0.0.0.0", port=5000)