# run_starcoder.py

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from prepare_data import load_and_inspect_mbpp, create_generation_prompt, create_bug_fixing_prompt

def setup_model():
    """Loads the StarCoder model and tokenizer from Hugging Face."""
    # Use a smaller, more manageable StarCoder model
    model_name = "bigcode/starcoderbase-1b"
    print(f"Loading model: {model_name}")
    
    # Check for GPU availability
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32, # bfloat16 for GPU, float32 for CPU
    ).to(device)

    print("Model and tokenizer loaded successfully.")
    return model, tokenizer, device

def generate_code(model, tokenizer, prompt, device):
    """Generates code using the StarCoder model."""
    print("\n--- Generating Code ---")
    # Encode the prompt
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    
    # Generate code
    outputs = model.generate(
        **inputs,
        max_new_tokens=150,  # Max number of new tokens to generate
        temperature=0.2,     # Lower temperature for more deterministic, less creative output
        top_k=50,            # Consider only the top 50 most likely tokens at each step
        do_sample=True,      # Enable sampling to avoid repetitive output
        pad_token_id=tokenizer.eos_token_id
    )
    
    # Decode the output and clean it up
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Return only the newly generated part
    completion = generated_text[len(prompt):]
    return completion

if __name__ == "__main__":
    model, tokenizer, device = setup_model()
    
    # 1. Code Generation Task
    mbpp_test_split = load_and_inspect_mbpp()
    generation_example = mbpp_test_split[10] # Use the same example as before
    generation_prompt = create_generation_prompt(generation_example)
    
    print("\n--- Task 1: Code Generation ---")
    print(f"Prompt:\n{generation_prompt}")
    generated_code = generate_code(model, tokenizer, generation_prompt, device)
    print("\n--- Generated Code ---")
    print(generated_code)
    
    # 2. Bug Fixing Task
    bug_fixing_prompt = create_bug_fixing_prompt()
    
    print("\n\n--- Task 2: Bug Fixing ---")
    print(f"Prompt:\n{bug_fixing_prompt}")
    fixed_code = generate_code(model, tokenizer, bug_fixing_prompt, device)
    print("\n--- Fixed Code ---")
    print(fixed_code)