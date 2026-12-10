"""Central constants for the whole project.

Every script and notebook imports its defaults from here (notebooks keep an
inline copy so they run standalone on Colab without cloning the repo first).
"""

# ---------------------------------------------------------------- model ----
# Official multimodal release (Apache-2.0).
# NOTE: Qwen3.5 is a unified VLM ("Causal LM with Vision Encoder") and
# REQUIRES transformers v5. For text-only usage we never feed images.
MODEL_ID = "Qwen/Qwen3.5-4B"
# Unsloth mirror used by the training pipeline (falls back to MODEL_ID).
UNSLOTH_MODEL_ID = "unsloth/Qwen3.5-4B"

MAX_SEQ_LENGTH = 2048

# ------------------------------------------------------------------ lora ----
LORA_R = 16
LORA_ALPHA = 16
LORA_DROPOUT = 0.0
LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]
RANDOM_STATE = 3407

# ------------------------------------------------------------- training ----
LEARNING_RATE = 2e-4
NUM_EPOCHS = 1
PER_DEVICE_BATCH_SIZE = 2
GRADIENT_ACCUMULATION_STEPS = 4
WARMUP_RATIO = 0.03

# ---------------------------------------------------------------- paths ----
LORA_OUTPUT_DIR = "outputs/qwen-persian-poet-lora"
MERGED_OUTPUT_DIR = "outputs/qwen-persian-poet-merged"
RESULTS_DIR = "results"
PROCESSED_DATA_DIR = "data/processed"

# ------------------------------------------------------------- sampling ----
# Per-source caps used when building the SFT dataset (src/data_prep.py).
SAMPLING = {
    "seed": 42,
    "val_ratio": 0.02,
    "persian_poetry_qa_max": 30_000,     # kakooch/persian-poetry-qa (1.37M)
    "persian_poems_github_max": 10_000,  # github Persian-Poem-Dataset
    "persian_books_kaggle_max": 15_000,  # Kaggle PersianBooks (16k books)
    "collection": {
        "mshojaei77/merged_persian_alpaca": 12_000,
        "ParsBench/Persian-NoRobots": 8_000,
        "universitytehran/SlimOrca": 8_000,
        "xmanii/Maux-Persian-SFT-30k": 8_000,
        "fibonacciai/shahname": 8_000,
    },
}

# ------------------------------------------------------------ generation ----
GENERATION_DEFAULTS = {
    "max_new_tokens": 512,
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "repetition_penalty": 1.1,
    "enable_thinking": False,
}
