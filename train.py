import torch
import transformers
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, DataCollatorForLanguageModeling

print("--- Step 2: Loading Model and Tokenizer on CPU ---")
# Use the StarCoder model ID
model_id = "bigcode/starcoderbase-1b"

# Load the tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_id)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Load the model directly on the CPU without quantization
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="cpu",
    dtype=torch.float32  # Use standard float32 for CPU
)
print("Model and tokenizer loaded successfully on CPU.\n")


print("--- Step 3: Loading and Manually Preparing Dataset ---")
dataset = load_dataset("mbpp", "sanitized", split="train")

def format_and_tokenize(example):
  # Format the prompt
  instruction = f"### Instruction:\nCreate a Python function to solve the following problem:\n{example['prompt']}"
  response = f"### Response:\n```python\n{example['code']}\n```"
  prompt = f"{instruction}\n\n{response}"
  
  # Tokenize the formatted prompt and add the end-of-sequence token
  result = tokenizer(prompt + tokenizer.eos_token)
  return result

# Apply the formatting and tokenization to the entire dataset
tokenized_dataset = dataset.map(format_and_tokenize, remove_columns=list(dataset.features))
print("Dataset loaded and tokenized successfully.\n")


print("--- Step 5: Defining Training Arguments ---")
training_args = transformers.TrainingArguments(
    per_device_train_batch_size=1,
    gradient_accumulation_steps=1,
    num_train_epochs=1,
    learning_rate=2e-4,
    fp16=False, # Must be False for CPU
    logging_steps=10,
    output_dir="mbpp_starcoder_finetuned_cpu",
)
print("Training arguments defined.\n")


print("--- Step 6: Creating and Running the Standard Trainer ---")
# The DataCollator handles batching and labels automatically for language modeling
data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

trainer = transformers.Trainer(
    model=model,
    train_dataset=tokenized_dataset,
    args=training_args,
    data_collator=data_collator,
)

print("Starting the training process on CPU...")
trainer.train()

print("\nTraining complete!")

trainer.save_model("./final_starcoder_model_cpu")
print("Final model saved to './final_starcoder_model_cpu'")