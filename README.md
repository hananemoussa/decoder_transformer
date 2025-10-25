## CSE6521 - Assignment 2: Addition with Seq2Seq Models (RNN vs. Transformer)

In this assignment, you will implement self-attention and a decoder-only transformer in PyTorch.

You will then train this model on addition with a small number of digits. Inputs look like `12+7` and targets like `19`.

For comparison, we have provided the baseline of an MLP that directly predicts the answer integer.

### Goals (what you’ll do)

1) Implement the Transformer following the provided code outline and tests.
   - See `a2/models/transformer_seq2seq.py` for the simplified reference and comments.
2) Compare the Transformer to the baselines.
   - Train models with small, reasonable hyperparameters.
   - Evaluate accuracy and discuss training dynamics and generalization.

### Environment setup

1) Use Python 3.11 (recommended). 3.10/3.12 also work.
2) Create and activate a virtual environment, then install requirements:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Run tests (quick sanity checks)

```bash
python -m pytest -q
```

You should see the forward-shape tests and mask tests pass after completing the implementation.

### Quick start (training)

Transformer (decoder-only, prefix-LM):

```bash
python -m a2.scripts.train_transformer --epochs 10 --max-digits 3 \
  --train-size 20000 --val-size 2000 --test-size 2000
```

MLP baseline (non-seq, weak reference):

```bash
python -m a2.scripts.train_mlp --epochs 10 --max-digits 3 \
  --train-size 20000 --val-size 2000 --test-size 2000 \
  --hidden-dim 256 --num-layers 2
```

Notes on the MLP:
- Predicts all target positions independently from a single feature vector derived from the parsed numbers (not autoregressive).
- Increase `--hidden-dim` or enable/disable `--no-digit-feat` to adjust capacity.

Notes:
- Defaults across `train_mlp.py` and `train_transformer.py` are aligned for fair comparison.
- You can override any hyperparameter via CLI flags; use `--help` on either script to see all options.

### What to compare (minimum)

- Final validation and test exact-match accuracy for both models.
- Training speed/efficiency: epochs to reach X% accuracy or wall-clock time (roughly is fine if on CPU).
- Generalization to harder inputs: e.g., train with `--max-digits 2` and test with `--max-digits 3`.

### Suggested experiments (optional but helpful)

- Transformer: vary number of heads/layers; change feedforward dim.
- Data: vary `--train-size` and `--max-digits` to see sample efficiency.

### Deliverables

- Short report that includes:
  - Setup: key hyperparameters and any deviations from defaults.
  - Figures: Learning curves (loss/accuracy) or summary tables over epochs.
  - Final validation/test accuracy for both models.
  - A brief analysis: which learns faster, which generalizes better, and why you think so.
  - A couple of decoded failure cases per model, with a short discussion.
  
### Submission checklist (be precise and reproducible)

Include all of the following:

- [ ] Code: your implemented decoder-only Transformer (and any minor MLP tweaks you used)
- [ ] Report: setup, methodology, results (tables/curves), analysis, failure cases
- [ ] Baseline: brief paragraph describing the MLP baseline (limitations + observed performance)
- [ ] Reproducibility: `runs.md` with exact commands for BOTH (Transformer + MLP baseline best run)
- [ ] Seeds & environment: seeds, OS, Python, PyTorch, CUDA (if used)
- [ ] Failure cases: at least 2 illustrative incorrect predictions per model with commentary
- [ ] Generalization experiment: documented command & results

### Repository layout

```
a2/
  vocab.py            # character vocabulary utilities
  data.py             # synthetic data generator and Dataset
  utils.py            # training utilities (metrics, seeding)
  models/
    transformer_seq2seq.py  # decoder-only Transformer (prefix-LM)
    mlp_addition.py    # simple non-seq MLP baseline
  scripts/
    train_transformer.py
    train_mlp.py
tests/
  test_transformer.py     # forward-shape tests
  test_masks.py       # prefix+causal mask tests
  test_mlp.py         # MLP forward-shape test
```

### Tips

- Tokenization and masking matter. Review how SOS/EOS/PAD are handled.
- Keep runs short first; verify metrics move in the right direction before scaling up.
- Set seeds (already implemented---see train_model.py) for reproducibility; try a couple of seeds for stability.

### Grading (indicative)

| Component | Points (approx) |
|-----------|-----------------|
| Correct decoder-only Transformer implementation (passes tests; masking/shape correctness) | 25 |
| MLP baseline usage & description (clear explanation of limitations; reported results) | 10 |
| Experimental methodology & reproducibility (runs.md, seeds, clear commands) | 10 |
| Core results: accuracy tables / curves (train/val/test for both models) | 15 |
| Generalization experiment (e.g., train on fewer digits / smaller train-size then evaluate harder) | 15 |
| Comparative analysis (why Transformer outperforms / failure cases interpretation) | 15 |
| Writing quality & clarity (concise, well-structured, figures labeled) | 10 |
| Total | 100 |

Extra credit (+5): Insightful ablation (e.g., heads/layers sweep, effect of removing positional embeddings, or feature ablation on the MLP) or a diagnostic analyzing specific error patterns.

### Submission

Submit as a zip file on Carmen.



