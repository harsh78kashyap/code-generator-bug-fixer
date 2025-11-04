import torch
import json
from transformers import AutoTokenizer, AutoModelForCausalLM

def evaluate_model():
    """
    Loads the fine-tuned model and evaluates it on the test dataset.
    """
    print("--- Loading the fine-tuned model ---")

    # Use the full, absolute path to your fine-tuned model
    model_path = r"C:\Users\HARSH KASHYAP\Desktop\code generation and bug fixing system\mbpp_starcoder_finetuned_cpu"

    # Load the tokenizer and model from the local path
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(model_path, device_map="cpu", dtype=torch.float32)
        print("Model loaded successfully.\n")
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # Load the test data
    test_data_path = "test_data.jsonl"
    try:
        with open(test_data_path, "r") as f:
            test_data = [json.loads(line) for line in f]
        print(f"Loaded {len(test_data)} examples from {test_data_path}\n")
    except FileNotFoundError:
        print(f"Error: {test_data_path} not found. Please run prepare_data.py first.")
        return

    # --- Generate Solutions for a Few Examples ---
    num_examples_to_test = 5 # Let's test the first 5 problems
    for i, example in enumerate(test_data[:num_examples_to_test]):
        print(f"--- Testing Example {i+1}/{num_examples_to_test} ---")
        problem_prompt = example['prompt']
        
        # Format the prompt for inference
        prompt = f"""### Instruction:
Create a Python function to solve the following problem:
{problem_prompt}

### Response:
```python
"""
        
        # Tokenize and generate
        inputs = tokenizer(prompt, return_tensors="pt").to("cpu")
        outputs = model.generate(**inputs, max_new_tokens=200)
        generated_code = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        print("Problem:")
        print(problem_prompt)
        print("\nGenerated Solution:")
        print(generated_code)
        print("-" * 20)

if __name__ == "__main__":
    evaluate_model()