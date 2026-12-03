"""v3's networks (design: Models and the bake-off). Each takes inputs.Encoder's three int64 arrays and returns the main
label's logits [batch, 5] and the Commercial flag's [batch, 2], in MAIN_LABELS' and COMMERCIAL's order.

A, StaticNet: an embedding initialized from the base's vectors and trained. The target is the mean of the rows of its
type-0 tokens and the context the mean of its type-1 tokens, special tokens and padding left out of both, each
L2-normalized as v1 pools (features.Embedder.pool), then concatenated. An empty segment pools to zeros. Then a linear
layer per head. quantized() is the 8-bit module that ships: its int8 rows and float32 scales come from
features.quantize, and each token's row is dequantized as it is gathered.

B and C, TransformerNet: the mean of the last hidden states over the attention mask, dropout 0.1, then a linear layer
per head. export.quantize stores their weights at 8 bits after export.
"""

import copy
from typing import TYPE_CHECKING, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from chatcls.features import quantize
from chatcls.v3.labels import COMMERCIAL, MAIN_LABELS

if TYPE_CHECKING:
    from transformers import PreTrainedModel

DROPOUT = 0.1
# A pooled half is divided by the larger of its norm and _EPS, clamping the squared norm before the square root: an
# empty segment's zero mean then gives zeros and a zero gradient, where the square root's gradient at 0 is infinite.
# torch's F.normalize does the same in torch, but the exporter writes it as ReduceL2, which it cannot bring down to
# opset 17 (export.to_onnx).
_EPS = 1e-12


def _pool(rows: Tensor, input_ids: Tensor, attention_mask: Tensor, token_type_ids: Tensor,
          special_ids: Sequence[int]) -> Tensor:
    """[batch, 2 d]: per row, the L2-normalized mean of the rows of the type-0 tokens, then of the type-1 tokens,
    leaving out masked positions and special_ids."""
    keep = attention_mask != 0
    for token_id in special_ids:
        keep = keep & (input_ids != token_id)
    halves = []
    for token_type in (0, 1):
        weight = (keep & (token_type_ids == token_type)).to(rows.dtype).unsqueeze(-1)
        mean = (rows * weight).sum(1) / weight.sum(1).clamp(min=1)
        halves.append(mean / torch.sqrt((mean * mean).sum(-1, keepdim=True).clamp(min=_EPS * _EPS)))
    return torch.cat(halves, dim=-1)


class _Pooled(nn.Module):
    """What StaticNet and its 8-bit module share: pooling a token's rows, and the two heads on the pooled vector."""

    special_ids: tuple[int, ...]
    main: nn.Linear
    commercial: nn.Linear

    def rows(self, input_ids: Tensor) -> Tensor:
        raise NotImplementedError

    def pool(self, input_ids: Tensor, attention_mask: Tensor, token_type_ids: Tensor) -> Tensor:
        return _pool(self.rows(input_ids), input_ids, attention_mask, token_type_ids, self.special_ids)

    def forward(self, input_ids: Tensor, attention_mask: Tensor, token_type_ids: Tensor) -> tuple[Tensor, Tensor]:
        pooled = self.pool(input_ids, attention_mask, token_type_ids)
        return self.main(pooled), self.commercial(pooled)


class StaticNet(_Pooled):
    """Candidate A. vectors [vocab, d] are the base's rows, row i for token id i; special_ids are left out of both
    pools (Encoder.special's values)."""

    def __init__(self, vectors: np.ndarray, special_ids: Sequence[int]):
        super().__init__()
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2:
            raise ValueError(f"the vectors are {vectors.shape}, not [vocab, dims]")
        self.special_ids = tuple(int(token_id) for token_id in special_ids)
        if not all(0 <= token_id < len(vectors) for token_id in self.special_ids):
            raise ValueError(f"special ids {self.special_ids} are not rows of the {len(vectors)} vectors")
        self.embedding = nn.Embedding.from_pretrained(torch.from_numpy(vectors.copy()), freeze=False)
        self.main = nn.Linear(2 * vectors.shape[1], len(MAIN_LABELS))
        self.commercial = nn.Linear(2 * vectors.shape[1], len(COMMERCIAL))

    def rows(self, input_ids: Tensor) -> Tensor:
        return self.embedding(input_ids)

    def quantized(self) -> nn.Module:
        """The net with its embedding at 8 bits, as it ships, on the CPU: features.quantize's int8 rows and float32
        scales of the rows as they are now, and copies of the heads, so that more training of this net leaves the
        module returned as it is."""
        q, scale = quantize(self.embedding.weight.detach().cpu().numpy())
        return _QuantizedStaticNet(q, scale, self.special_ids, self.main, self.commercial)


class _QuantizedStaticNet(_Pooled):
    """StaticNet with int8 rows q [vocab, d] and float32 scales [vocab, 1]. Each token gathers its own row and scale
    and multiplies them, so neither torch nor the exported graph ever dequantizes the whole matrix."""

    def __init__(self, q: np.ndarray, scale: np.ndarray, special_ids: tuple[int, ...], main: nn.Linear,
                 commercial: nn.Linear):
        super().__init__()
        self.register_buffer("q", torch.from_numpy(q.copy()))
        self.register_buffer("scale", torch.from_numpy(scale.reshape(-1, 1).copy()))
        self.special_ids = special_ids
        self.main, self.commercial = copy.deepcopy(main).cpu(), copy.deepcopy(commercial).cpu()

    def rows(self, input_ids: Tensor) -> Tensor:
        return F.embedding(input_ids, self.q).to(torch.float32) * F.embedding(input_ids, self.scale)


class TransformerNet(nn.Module):
    """Candidates B and C: model, a transformers encoder such as BertModel, with the pooling and the heads."""

    def __init__(self, model: "PreTrainedModel"):
        super().__init__()
        self.encoder = model
        hidden = model.config.hidden_size
        self.dropout = nn.Dropout(DROPOUT)
        self.main = nn.Linear(hidden, len(MAIN_LABELS))
        self.commercial = nn.Linear(hidden, len(COMMERCIAL))

    def forward(self, input_ids: Tensor, attention_mask: Tensor, token_type_ids: Tensor) -> tuple[Tensor, Tensor]:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                              token_type_ids=token_type_ids).last_hidden_state
        weight = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = self.dropout((hidden * weight).sum(1) / weight.sum(1).clamp(min=1))
        return self.main(pooled), self.commercial(pooled)
