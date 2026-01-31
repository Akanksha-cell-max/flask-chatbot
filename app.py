from flask import Flask, render_template, request, jsonify
import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

knowledge_base = {
    "what is artificial intelligence": "Artificial Intelligence is the ability of machines to perform tasks that normally require human intelligence.",
    "what is machine learning": "Machine Learning is a subset of AI that enables systems to learn from data.",
    "what is python": "Python is a popular programming language known for its simplicity.",
    "what is blockchain": "Blockchain is a decentralized and secure digital ledger.",
    "what is data science": "Data Science focuses on extracting insights from data.",
    "who created python": "Python was created by Guido van Rossum.",
    "what is cloud computing": "Cloud computing delivers computing services over the internet."
}

fallback_responses = [
    "That's an interesting question. I'm still learning about it.",
    "I don't have an exact answer, but I can help with related topics.",
    "Can you please rephrase the question?"
]

vectorizer = TfidfVectorizer()
questions = list(knowledge_base.keys())
question_vectors = vectorizer.fit_transform(questions)

def get_bot_response(user_input):
    greetings = ["hi", "hello", "hey", "hii"]

    if any(word in user_input for word in greetings):
        return random.choice([
            "Hello! 😊 How can I help you?",
            "Hi there! Ask me anything.",
            "Hey! What would you like to know?"
        ])

    user_vector = vectorizer.transform([user_input])
    similarity = cosine_similarity(user_vector, question_vectors)
    best_score = similarity.max()
    best_index = similarity.argmax()

    if best_score > 0.35:
        return knowledge_base[questions[best_index]]
    else:
        return random.choice(fallback_responses)


@app.route("/")
def index():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    user_message = request.json.get("message").lower()
    bot_reply = get_bot_response(user_message)
    return jsonify({"reply": bot_reply})

if __name__ == "__main__":
    app.run(debug=True)
