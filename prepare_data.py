import json
from datasets import load_dataset

def prepare_and_save_data():
    """
    Downloads the MBPP dataset, splits it into training and testing sets,
    and saves them to local .jsonl files.
    """
    print("Loading the MBPP dataset from Hugging Face...")
    # Load the sanitized version of the dataset
    dataset = load_dataset("mbpp", "sanitized")

    # The dataset is already split into 'train', 'test', and 'validation'
    # We will use the predefined 'train' and 'test' splits.
    train_data = dataset['train']
    test_data = dataset['test']

    print(f"Found {len(train_data)} examples for training.")
    print(f"Found {len(test_data)} examples for testing.")

    # --- Save Training Data ---
    train_output_path = "train_data.jsonl"
    print(f"Saving training data to {train_output_path}...")
    with open(train_output_path, "w") as f:
        for example in train_data:
            f.write(json.dumps(example) + "\n")

    # --- Save Testing Data ---
    test_output_path = "test_data.jsonl"
    print(f"Saving testing data to {test_output_path}...")
    with open(test_output_path, "w") as f:
        for example in test_data:
            f.write(json.dumps(example) + "\n")

    print("\nData preparation complete!")
    print(f"Training data saved at: {train_output_path}")
    print(f"Testing data saved at: {test_output_path}")

if __name__ == "__main__":
    prepare_and_save_data()