from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="deepseek-ai/DeepSeek-V4.1-Flash-1017",
    local_dir="./tokenizer_files",
    allow_patterns=[
        "tokenizer.json",
        "tokenizer_config.json",
        "config.json",
        "encoding/*",
    ],
)

print("Download completed!")
