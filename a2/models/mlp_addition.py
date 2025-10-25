from __future__ import annotations

"""Simple non-seq2seq MLP baseline.

This model treats each input example as two integers (a,b) parsed from the source
string form "a+b" (without spaces) and predicts the sum string token-by-token.

Approach:
- Parse source tokens (already numerical chars plus '+'). Extract the two numbers.
- Convert numbers to integer tensors (B,).
- Represent (a,b) via embeddings of their digits or directly as normalized scalars.
  Here we use a small feature vector:
    [ log10(a+1) , log10(b+1) , log10(a+b+1) , a/(10^max_digits) , b/(10^max_digits) ]
  plus optional digit one-hot summaries (counts of each digit) which empirically help.
- A feed-forward network maps this feature vector to a fixed hidden representation.
- We predict the entire output sequence length equal to (tgt_len - 1) teacher-forced
  positions (like other models) using a linear layer across each time step by reusing
  the same hidden representation broadcast across time.

Limitations:
- Ignores auto-regressive structure; predicts all next-step logits independently.
- Serves only as a weak baseline for comparison to seq-to-seq models.

Interface:
forward(src: LongTensor[B,S], src_lens: LongTensor[B], tgt: LongTensor[B,T]) -> FloatTensor[B,T-1,V]
Matches the Transformer/RNN forward output so training scripts can be adapted easily.
"""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


@dataclass
class MLPConfig:
    vocab_size: int
    max_digits: int  # needed to scale numeric features
    hidden_dim: int = 128
    num_layers: int = 2
    digit_feat: bool = True  # include per-digit count features for a and b
    max_output_len: int = 8  # maximum (T-1) length expected for positional embeddings
    pos_emb: bool = True     # learn per-position embeddings to let time steps differ


class MLPAddition(nn.Module):
    def __init__(self, config: MLPConfig, pad_id: int, sos_id: int, eos_id: int) -> None:
        super().__init__()
        self.config = config
        self.pad_id = pad_id
        self.sos_id = sos_id
        self.eos_id = eos_id

        base_feat_dim = 5  # log10(a+1), log10(b+1), log10(a+b+1), norm a, norm b
        digit_feat_dim = 20  # counts for digits 0-9 for a and b (2*10)
        in_dim = base_feat_dim + (digit_feat_dim if config.digit_feat else 0)

        layers = []
        dim = in_dim
        for i in range(config.num_layers - 1):
            layers.append(nn.Linear(dim, config.hidden_dim))
            layers.append(nn.ReLU())
            dim = config.hidden_dim
        # final hidden representation
        self.mlp = nn.Sequential(*layers)
        self.final_proj = nn.Linear(dim, config.hidden_dim)
        self.out_proj = nn.Linear(config.hidden_dim, config.vocab_size)
        if config.pos_emb:
            # +1 safety margin; target length excludes initial SOS so (T-1) <= max_output_len
            self.positional = nn.Embedding(config.max_output_len, config.hidden_dim)
        else:
            self.positional = None

    def _parse_numbers(self, src: torch.Tensor, pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Parse integer pair (a,b) from tokenized source sequences.

        Source format: <sos> DIGITS '+' DIGITS <eos/pad>
        We decode by walking tokens, skipping specials/pad, identifying the plus sign.
        Assumes vocabulary order consistent with project (digits and '+').
        """
        # We need to map token ids back to chars. Instead of depending on vocab object,
        # infer: pad_id, sos_id=pad_id+1, eos_id=pad_id+2, then digits start after that.
        sos_id = self.sos_id
        eos_id = self.eos_id
        # '+' position in vocab is after digits? In provided default_vocab symbols list: '0-9' then '+'.
        # default_vocab builds: [pad,sos,eos, '0','1',...,'9','+']
        plus_id = pad_id + 1 + 1 + 10  # pad,sos,eos => +2 offset, digits 0-9 => +10
        digit0_id = pad_id + 3  # index of '0'

        a_vals: list[int] = []
        b_vals: list[int] = []
        for seq in src:  # seq: [S]
            digits_a: list[int] = []
            digits_b: list[int] = []
            part_b = False
            for tok in seq.tolist():
                if tok in (pad_id, sos_id, eos_id):
                    continue
                if tok == plus_id:
                    part_b = True
                    continue
                # digit
                d = tok - digit0_id
                if 0 <= d <= 9:
                    if not part_b:
                        digits_a.append(d)
                    else:
                        digits_b.append(d)
            # convert digits list to integer
            def digits_to_int(ds: list[int]) -> int:
                if not ds:
                    return 0
                val = 0
                for d in ds:
                    val = val * 10 + d
                return val
            a_vals.append(digits_to_int(digits_a))
            b_vals.append(digits_to_int(digits_b))
        a_tensor = torch.tensor(a_vals, device=src.device, dtype=torch.long)
        b_tensor = torch.tensor(b_vals, device=src.device, dtype=torch.long)
        return a_tensor, b_tensor

    def _build_features(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # base numeric features
        a_f = a.float()
        b_f = b.float()
        s_f = (a + b).float()
        denom = 10 ** self.config.max_digits
        base = torch.stack([
            torch.log10(a_f + 1.0),
            torch.log10(b_f + 1.0),
            torch.log10(s_f + 1.0),
            a_f / denom,
            b_f / denom,
        ], dim=1)
        if not self.config.digit_feat:
            return base
        # digit count features for a and b separately
        def digit_counts(x: torch.Tensor) -> torch.Tensor:
            # returns [B,10]
            counts = torch.zeros(x.size(0), 10, device=x.device)
            tmp = x.clone()
            for _ in range(self.config.max_digits):
                d = tmp % 10
                counts.scatter_add_(1, d.unsqueeze(1), torch.ones_like(d, dtype=counts.dtype).unsqueeze(1))
                tmp = tmp // 10
            return counts
        feats = torch.cat([base, digit_counts(a), digit_counts(b)], dim=1)
        return feats

    def forward(self, src: torch.Tensor, src_lens: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:  # noqa: D401
        # Parse numbers from src and build features
        a, b = self._parse_numbers(src, self.pad_id)
        feats = self._build_features(a, b)
        h = self.mlp(feats)
        h = self.final_proj(h)  # [B, hidden]
        B, hidden = h.shape
        # Teacher forcing target length (predict next tokens for positions 1..T-1)
        T = tgt.size(1)
        Lt = T - 1
        h_rep = h.unsqueeze(1).expand(B, Lt, hidden)  # broadcast base representation
        if self.positional is not None:
            # clamp Lt to configured maximum (if exceeded, fall back to last embedding)
            pos_ids = torch.arange(Lt, device=src.device).clamp(max=self.config.max_output_len - 1)
            pos_emb = self.positional(pos_ids)  # [Lt, hidden]
            h_rep = h_rep + pos_emb.unsqueeze(0)
        logits = self.out_proj(h_rep)
        return logits
