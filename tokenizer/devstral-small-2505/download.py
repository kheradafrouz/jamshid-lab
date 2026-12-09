from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="mistralai/Devstral-Small-2505",
    local_dir="./tokenizer_files",
    allow_patterns=[
        "tekken.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "params.json",
    ],
)