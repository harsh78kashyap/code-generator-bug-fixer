import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

print("--- Loading the fine-tuned model ---")

# Use the correct path to your saved model
model_path = r"C:\Users\HARSH KASHYAP\Desktop\code generation and bug fixing system\mbpp_starcoder_finetuned_cpu"

# Load the tokenizer and model from the local path.
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path, device_map="cpu", dtype=torch.float32)

print("Model loaded successfully.\n")


print("--- Generating Code ---")
# IMPORTANT: You must use the same prompt format you used for training.
new_problem = "Write a Python function that finds the nth Fibonacci number."

# Format the prompt
prompt = f"""### Instruction:
Create a Python function to solve the following problem:
{new_problem}

### Response:
```python
"""

# Tokenize the input prompt
inputs = tokenizer(prompt, return_tensors="pt").to("cpu")

# Generate text
outputs = model.generate(
    **inputs,
    max_new_tokens=150,
)

# Decode the generated tokens into text
generated_code = tokenizer.decode(outputs[0], skip_special_tokens=True)

print("\n--- Generated Code ---")
print(generated_code)