from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="mistralai/Mistral-7B-v0.3",
    local_dir="./tokenizer_files",
    allow_patterns=[
        "tokenizer.json",
        "special_tokens_map.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "tokenizer.model.v3",
    ],
)