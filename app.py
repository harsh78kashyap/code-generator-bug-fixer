import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import logging
from flask import Flask, request, jsonify

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- Load Model and Tokenizer ---
logger.info("Loading StarCoder model and tokenizer...")

MODEL_ID = "bigcode/starcoderbase-1b"

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Load model (optimized for GPU T4)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.float16,   # ✅ updated (instead of torch_dtype)
    device_map="auto"
)

logger.info("Model loaded successfully!")

# --- Flask App ---
app = Flask(__name__)

@app.route("/generate", methods=["POST"])
def generate_code():
    try:
        data = request.get_json()
        prompt = data.get("prompt", "")

        if not prompt.strip():
            return jsonify({"error": "Prompt cannot be empty"}), 400

        # Format prompt
        formatted_prompt = f"""### Instruction:
{prompt}

### Response:
```python
"""

        # Tokenize input
        inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model.device)

        # Generate
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=True,
            temperature=0.7,
            top_p=0.95,
            top_k=50,
            pad_token_id=tokenizer.eos_token_id
        )

        # Decode output
        generated_code = tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Extract only the response part
        response = generated_code.split("### Response:")[-1].strip()

        return jsonify({"generated_code": response})

    except Exception as e:
        logger.error(f"Error: {e}")
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    logger.info("🚀 Starting Flask server on http://127.0.0.1:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)
