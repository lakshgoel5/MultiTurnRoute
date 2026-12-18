gunzip -kf data_gen/full/dataset/chat.jsonl.gz

uv sync --extra data-gen

# all-MiniLM-L6-v2
uv run python -c "
from transformers import AutoTokenizer, AutoModel
m = 'sentence-transformers/all-MiniLM-L6-v2'
AutoTokenizer.from_pretrained(m).save_pretrained('./models/all-MiniLM-L6-v2')
AutoModel.from_pretrained(m).save_pretrained('./models/all-MiniLM-L6-v2')
"


# Create embeddings
uv run python scripts/data_gen/build_dataset.py \
  --embeddings-only \
  --out-dir data_gen/full/dataset

# Train
uv run multiturnserve train \
  --router cor \
  --data data_gen/full/dataset \
  --models Qwen3-0.6B Qwen3-8B Qwen3-14B Qwen3-32B Qwen3-Next-80B-A3B-Instruct \
  --epochs 20 --seed 0 \
  --out runs/cor_qwen3_5model

# Static replay benchmark
uv run multiturnserve arena replay \
  --data data_gen/full/dataset \
  --models Qwen3-0.6B Qwen3-8B Qwen3-14B Qwen3-32B Qwen3-Next-80B-A3B-Instruct \
  --epochs 20 --seed 0 \
  --name qwen3_5model

# Leaderboard
uv run multiturnserve arena leaderboard \
  runs/arena/qwen3_5model/results.json \
  --out runs/arena/qwen3_5model/LEADERBOARD.md