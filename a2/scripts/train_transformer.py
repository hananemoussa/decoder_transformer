from __future__ import annotations

import argparse
from typing import Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from a2.data import AdditionDataset, collate_fn, generate_dataset
from a2.models.transformer_seq2seq import TransformerConfig, TransformerSeq2Seq
from a2.utils import sequence_exact_match, set_seed
from a2.vocab import default_vocab


def train_one_epoch(model: TransformerSeq2Seq, loader: DataLoader, criterion: nn.Module, optimizer: torch.optim.Optimizer, device: torch.device, epoch: int | None = None) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_acc = 0.0
    seen = 0
    bar = tqdm(loader, desc=f"Train epoch {epoch}" if epoch is not None else "Train", unit="batch", leave=False, total=len(loader))
    for src, src_lens, tgt, _ in bar:
        src, src_lens, tgt = src.to(device), src_lens.to(device), tgt.to(device)
        optimizer.zero_grad()
        logits = model(src, src_lens, tgt)
        gold = tgt[:, 1:]
        loss = criterion(logits.reshape(-1, logits.size(-1)), gold.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        with torch.no_grad():
            pred = logits.argmax(dim=-1)
            acc = sequence_exact_match(pred, gold, pad_id=model.pad_id)
        total_loss += loss.item()
        total_acc += acc
        seen += 1
        bar.set_postfix({"loss": f"{total_loss/seen:.4f}", "acc": f"{total_acc/seen:.4f}"})
    n = len(loader)
    return total_loss / n, total_acc / n


@torch.no_grad()
def evaluate(model: TransformerSeq2Seq, loader: DataLoader, criterion: nn.Module, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    seen = 0
    bar = tqdm(loader, desc="Eval", unit="batch", leave=False, total=len(loader))
    for src, src_lens, tgt, _ in bar:
        src, src_lens, tgt = src.to(device), src_lens.to(device), tgt.to(device)
        logits = model(src, src_lens, tgt)
        gold = tgt[:, 1:]
        loss = criterion(logits.reshape(-1, logits.size(-1)), gold.reshape(-1))
        pred = logits.argmax(dim=-1)
        acc = sequence_exact_match(pred, gold, pad_id=model.pad_id)
        total_loss += loss.item()
        total_acc += acc
        seen += 1
        bar.set_postfix({"loss": f"{total_loss/seen:.4f}", "acc": f"{total_acc/seen:.4f}"})
    n = len(loader)
    return total_loss / n, total_acc / n


@torch.no_grad()
def collect_failure_cases(model: TransformerSeq2Seq, loader: DataLoader, vocab, device: torch.device, max_failures: int = 5) -> list:
    """Collect examples where the model makes incorrect predictions."""
    model.eval()
    failures = []
    
    for src, src_lens, tgt, _ in loader:
        if len(failures) >= max_failures:
            break
            
        src, src_lens, tgt = src.to(device), src_lens.to(device), tgt.to(device)
        logits = model(src, src_lens, tgt)
        gold = tgt[:, 1:]
        pred = logits.argmax(dim=-1)
        
        # Check each example in the batch
        for i in range(src.size(0)):
            if len(failures) >= max_failures:
                break
                
            # Get lengths for this example
            src_len = src_lens[i].item()
            pred_seq = pred[i]
            gold_seq = gold[i]
            
            # Find actual end of sequences (before padding)
            gold_end = len(gold_seq)
            for j, token_id in enumerate(gold_seq):
                if token_id == model.pad_id:
                    gold_end = j
                    break
            
            pred_end = len(pred_seq)
            for j, token_id in enumerate(pred_seq):
                if token_id == model.pad_id:
                    pred_end = j
                    break
            
            # Check if prediction matches gold
            pred_trimmed = pred_seq[:pred_end]
            gold_trimmed = gold_seq[:gold_end]
            
            if not torch.equal(pred_trimmed, gold_trimmed):
                # Decode the sequences
                src_text = vocab.decode(src[i][:src_len].cpu().tolist())
                pred_text = vocab.decode(pred_trimmed.cpu().tolist())
                gold_text = vocab.decode(gold_trimmed.cpu().tolist())
                
                failures.append({
                    "input": src_text,
                    "predicted": pred_text,
                    "expected": gold_text
                })
    
    return failures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--nhead", type=int, default=4)  # ensure d_model % nhead == 0
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--ffn-dim", type=int, default=256)
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.1,
        help="Ignored by simplified model (no dropout implemented); kept for CLI compatibility",
    )
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-digits", type=int, default=3)
    parser.add_argument("--test-max-digits", type=int, default=None, help="Max digits for test set (defaults to --max-digits)")
    parser.add_argument("--train-size", type=int, default=20000)
    parser.add_argument("--val-size", type=int, default=2000)
    parser.add_argument("--test-size", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = default_vocab()

    # Use test_max_digits if specified, otherwise use max_digits for all datasets
    test_max_digits = args.test_max_digits if args.test_max_digits is not None else args.max_digits
    
    train_ex = generate_dataset(args.train_size, args.max_digits)
    val_ex = generate_dataset(args.val_size, args.max_digits)
    test_ex = generate_dataset(args.test_size, test_max_digits)

    train_ds = AdditionDataset(train_ex, vocab)
    val_ds = AdditionDataset(val_ex, vocab)
    test_ds = AdditionDataset(test_ex, vocab)

    collate = lambda b: collate_fn(b, pad_id=vocab.pad_id)  # noqa: E731
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    print(f"Datasets: train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")
    print(f"Max digits: train/val={args.max_digits}, test={test_max_digits}")
    print(f"Batches: train={len(train_loader)} val={len(val_loader)} test={len(test_loader)}")

    model = TransformerSeq2Seq(
        TransformerConfig(
            vocab_size=vocab.size,
            d_model=args.d_model,
            nhead=args.nhead,
            num_layers=args.num_layers,
            dim_feedforward=args.ffn_dim,
            dropout=args.dropout,
            max_len=128,
        ),
        pad_id=vocab.pad_id,
        sos_id=vocab.sos_id,
        eos_id=vocab.eos_id,
    ).to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_id)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    best_val = 0.0
    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        print(f"Epoch {epoch:02d} | train loss {train_loss:.4f} acc {train_acc:.4f} | val loss {val_loss:.4f} acc {val_acc:.4f}")
        if val_acc > best_val:
            best_val = val_acc

    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"Test  | loss {test_loss:.4f} acc {test_acc:.4f}")
    
    # Collect and display failure cases
    print(f"\n{'='*60}")
    print("FAILURE CASE ANALYSIS - Transformer")
    print(f"{'='*60}")
    
    failures = collect_failure_cases(model, test_loader, vocab, device, max_failures=5)
    
    if failures:
        for i, failure in enumerate(failures, 1):
            print(f"\nFailure {i}:")
            print(f"  Input:     {failure['input']}")
            print(f"  Expected:  {failure['expected']}")
            print(f"  Predicted: {failure['predicted']}")
            
            # Try to analyze the type of error
            try:
                input_parts = failure['input'].split('+')
                if len(input_parts) == 2:
                    num1, num2 = int(input_parts[0]), int(input_parts[1])
                    correct_answer = num1 + num2
                    expected_answer = int(failure['expected']) if failure['expected'].isdigit() else "N/A"
                    predicted_answer = int(failure['predicted']) if failure['predicted'].isdigit() else "N/A"
                    
                    print(f"  Analysis:  {num1} + {num2} = {correct_answer}")
                    if predicted_answer != "N/A":
                        if isinstance(predicted_answer, int):
                            error = predicted_answer - correct_answer
                            print(f"             Model predicted {predicted_answer} (off by {error})")
                    else:
                        print(f"             Model produced non-numeric output: '{failure['predicted']}'")
                else:
                    print(f"  Analysis:  Malformed input")
            except:
                print(f"  Analysis:  Unable to parse numerical values")
    else:
        print("No failure cases found in test set!")


if __name__ == "__main__":
    main()



