from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="FacebookAI/xlm-roberta-base",
    local_dir="./tokenizer_files",
    allow_patterns=[
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "sentencepiece.bpe.model",
    ],
)