import torch

from a2.vocab import default_vocab
from a2.data import AdditionDataset, collate_fn, generate_dataset
from a2.models.mlp_addition import MLPAddition, MLPConfig


def test_mlp_forward():
    vocab = default_vocab()
    ds = AdditionDataset(generate_dataset(8, max_digits=2), vocab)
    src, src_lens, tgt, _ = collate_fn([ds[0], ds[1]], pad_id=vocab.pad_id)
    model = MLPAddition(
        MLPConfig(vocab_size=vocab.size, max_digits=2, hidden_dim=32, num_layers=2, digit_feat=True),
        pad_id=vocab.pad_id,
        sos_id=vocab.sos_id,
        eos_id=vocab.eos_id,
    )
    logits = model(src, src_lens, tgt)
    assert logits.shape[0] == src.shape[0]
    # Predict T-1 steps
    assert logits.shape[1] == tgt.shape[1] - 1
    assert logits.shape[-1] == vocab.size
