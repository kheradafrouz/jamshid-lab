from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="google/gemma-3-4b-it",
    local_dir="./tokenizer_files",
    allow_patterns=[
        "tokenizer.model",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
    ],
)