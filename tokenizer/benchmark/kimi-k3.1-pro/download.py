from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="moonshotai/Kimi-K3.1-Pro",
    local_dir="./tokenizer_files",
    allow_patterns=[
        "tokenizer_config.json",
        "tokenization_kimi.py",
        "encoding_k3.py",
        "tiktoken.model",
        "config.json",
        "configuration_kimi_k3.py",
        "encoding_k3.py"
    ],
)