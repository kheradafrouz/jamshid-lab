from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="meta-models/Muse-Spark-Open-816B-A42B",
    local_dir="./tokenizer_files",
    allow_patterns=[
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "l4_200k_base",
    ],
)