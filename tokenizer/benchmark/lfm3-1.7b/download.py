
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="LiquidAI/LFM3-1.7B-Base",
    local_dir="./tokenizer_files",
    allow_patterns=[
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    ],
)
