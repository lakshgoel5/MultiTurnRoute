# How to run
1. For % usage at each lambda
```bash
python scripts/analysis/model_usage.py <folders...>
```

2. Model wise avg score
```bash
python scripts/analysis/model_avg_scores.py <folders... or files...>
```

3. 3 metrics for a particular model
```bash
uv run python -m multiturnserve.cli arena score \
  --log runs/relative/auto-regressive/cor_wildchat100 \
  --reference runs/relative/auto-regressive/always80b_wildchat100
```

4. Comparison table
```bash
python scripts/analysis/comparison_models.py runs/pointwise/auto-regressive_deepseek/*
```

5. Inspect
```bash
python3 scripts/analysis/build_inspector.py
open inspector/index.html
```