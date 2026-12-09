from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="microsoft/Phi-3-mini-4k-instruct",
    local_dir="./tokenizer_files",
    allow_patterns=[
        "tokenizer.json",
        "added_tokens.json",
        "merges.txt",
        "tokenizer_config.json",
        "tokenizer.model",
    ],
)