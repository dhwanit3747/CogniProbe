from flask import Flask, request, jsonify
from flask_cors import CORS
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
from model import get_similarity_score

app = Flask(__name__)
CORS(app)

# Load FLAN-T5 model for question generation
tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)


def generate_questions_text(prompt: str) -> str:
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, padding="longest")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    outputs = model.generate(
        **inputs,
        max_length=200,
        num_beams=4,
        early_stopping=True,
        no_repeat_ngram_size=2,
    )
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return text.strip()


@app.route("/generate-questions", methods=["POST"])
def generate_questions():
    data = request.json
    answer = data.get("answer", "").strip()

    if not answer:
        return jsonify({"error": "Answer is required."}), 400

    prompt = (
        f"A student answered: {answer}. Generate 3 short questions:\n"
        "1. Application-based\n"
        "2. Conceptual\n"
        "3. Tricky"
    )

    try:
        questions = generate_questions_text(prompt)
        return jsonify({"questions": questions})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/evaluate", methods=["POST"])
def evaluate():
    data = request.json
    original = data["original"]
    followups = data["followups"]

    score = get_similarity_score(original, followups)

    if score > 0.85:
        result = "Memorized ❌"
    elif score > 0.6:
        result = "Partial Understanding ⚠️"
    else:
        result = "Conceptual Understanding ✅"

    return jsonify({"result": result, "score": score})


@app.route("/health", methods=["GET"])
def health_check():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)