
import json
import shutil
from pathlib import Path
from tokenizers import AddedToken, Tokenizer

# Directories
BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "hf_tokenizer"
OUTPUT_DIR = BASE_DIR / "final_tokenizer"

TOKENIZER_JSON = INPUT_DIR / "tokenizer.json"
CONFIG_JSON = INPUT_DIR / "tokenizer_config.json"
TIKTOKEN_MODEL = INPUT_DIR / "tiktoken" / "tokenizer.model"

# Special tokens to add
NEW_SPECIAL_TOKENS = [
    # Message structure
    "<|message_start|>",
    "<|header_sep|>",
    "<|message_end|>",
    "<|meta_sep|>",
    "<|meta_start|>",

    # Reasoning / thinking
    "<|thinking_start|>",
    "<|thinking_end|>",
    "<|refusal|>",
    "<|untrusted_start|>",
    "<|untrusted_end|>",

    # Tool calling
    "<|tool_call|>",
    "<|tool_response|>",
    "<|handoff|>",

    # Structured output
    "<|json|>",

    # Code completion (Fill-in-the-Middle)
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",

    # Multimodal
    "<|image|>",
    "<|audio|>",
    "<|audio_text|>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<|video_frame|>",

    # Padding
    "<|pad|>",
]


def main():
    # Validate input files
    required_files = [
        TOKENIZER_JSON,
        CONFIG_JSON,
        TIKTOKEN_MODEL,
    ]

    for file in required_files:
        if not file.is_file():
            raise FileNotFoundError(f"Missing required file: {file}")

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load tokenizer
    tokenizer = Tokenizer.from_file(str(TOKENIZER_JSON))

    old_vocab_size = tokenizer.get_vocab_size()

    # Detect existing special tokens
    with open(TOKENIZER_JSON, "r", encoding="utf-8") as f:
        original_data = json.load(f)

    existing_tokens = {
        item["content"]
        for item in original_data.get("added_tokens", [])
    }

    # Add only missing tokens
    tokens_to_add = [
        AddedToken(
            token,
            special=True,
            normalized=False,
            single_word=False,
            lstrip=False,
            rstrip=False,
        )
        for token in NEW_SPECIAL_TOKENS
        if token not in existing_tokens
    ]

    added_count = tokenizer.add_special_tokens(tokens_to_add)

    new_vocab_size = tokenizer.get_vocab_size()

    # Save tokenizer.json
    output_tokenizer = OUTPUT_DIR / "tokenizer.json"
    tokenizer.save(str(output_tokenizer))

    # Update tokenizer_config.json
    with open(CONFIG_JSON, "r", encoding="utf-8") as f:
        config = json.load(f)

    extra_tokens = config.get("extra_special_tokens", [])

    for token in NEW_SPECIAL_TOKENS:
        if token not in extra_tokens:
            extra_tokens.append(token)

    config["extra_special_tokens"] = extra_tokens

    # Preserve existing tokenizer configuration
    with open(
        OUTPUT_DIR / "tokenizer_config.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            config,
            f,
            ensure_ascii=False,
            indent=2
        )

    # Copy tiktoken directory without modifying its contents
    shutil.copytree(
        INPUT_DIR / "tiktoken",
        OUTPUT_DIR / "tiktoken",
        dirs_exist_ok=True
    )

    # Verify output tokenizer
    verified = Tokenizer.from_file(str(output_tokenizer))

    for token in NEW_SPECIAL_TOKENS:
        assert verified.token_to_id(token) is not None, (
            f"Verification failed: {token}"
        )

    # Report
    print("=" * 55)
    print("TOKENIZER UPDATE SUCCESSFUL")
    print("=" * 55)

    print(f"Original vocabulary size : {old_vocab_size}")
    print(f"New vocabulary size      : {new_vocab_size}")
    print(f"Tokens added             : {added_count}")
    print(f"Output directory         : {OUTPUT_DIR}")

    print("\nToken IDs:")

    for token in NEW_SPECIAL_TOKENS:
        print(f"{token:30} -> {verified.token_to_id(token)}")

    print("\nOutput structure:")
    print("final_tokenizer/")
    print("├── tokenizer.json")
    print("├── tokenizer_config.json")
    print("└── tiktoken/")
    print("    └── tokenizer.model")

    print("\nAll checks passed!")


if __name__ == "__main__":
    main()
