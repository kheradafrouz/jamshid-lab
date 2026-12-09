from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="ibnsina-llm/ibnsina-1.5b",
    local_dir="./original_tokenizer_files",
    allow_patterns=[
        "tokenizer.pkl",
        "token_bytes.pt",
        "params",
    ],
)