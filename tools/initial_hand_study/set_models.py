"""Shared card encoders for the offline initial-hand architecture study."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class ModelSpec:
    kind: str
    card_width: int
    state_width: int = 22
    latent: int = 32
    hidden: int = 64
    dropout: float = 0.1
    hand_size: int = 9
    heads: int = 4


class CardModel(nn.Module):
    def __init__(self, spec: ModelSpec, summary_width: int) -> None:
        super().__init__()
        self.spec = spec
        self.encoder = nn.Sequential(
            nn.Linear(spec.card_width, spec.latent),
            nn.ReLU(),
            nn.Linear(spec.latent, spec.latent),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(summary_width + spec.state_width, spec.hidden),
            nn.ReLU(),
            nn.Dropout(spec.dropout),
            nn.Linear(spec.hidden, 3),
        )
        if spec.kind == "residual_pairwise":
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def encode(self, cards: Tensor) -> Tensor:
        """Apply the same transform to each card of a batch or catalogue table."""
        return self.encoder(cards)

    def summarize(self, encoded: Tensor) -> Tensor:
        raise NotImplementedError

    def forward_encoded(self, encoded: Tensor, state: Tensor, base_logits: Tensor | None = None) -> Tensor:
        logits = self.head(torch.cat((self.summarize(encoded), state), dim=1))
        if self.spec.kind == "residual_pairwise":
            if base_logits is None:
                raise ValueError("residual pairwise prediction requires base logits")
            return base_logits.detach() + logits
        if base_logits is not None:
            raise ValueError("base logits are only used by residual pairwise prediction")
        return logits

    def forward(self, cards: Tensor, state: Tensor, base_logits: Tensor | None = None) -> Tensor:
        return self.forward_encoded(self.encode(cards), state, base_logits)


class SharedFlatten(CardModel):
    def __init__(self, spec: ModelSpec) -> None:
        super().__init__(spec, 2 * spec.hand_size * spec.latent)

    def summarize(self, encoded: Tensor) -> Tensor:
        return encoded.flatten(1)


class DeepSets(CardModel):
    def __init__(self, spec: ModelSpec) -> None:
        super().__init__(spec, 2 * spec.latent)

    def summarize(self, encoded: Tensor) -> Tensor:
        return encoded.sum(dim=2).flatten(1)


def _pair_mlp(latent: int, width: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(3 * latent, width), nn.ReLU(),
                         nn.Linear(width, width), nn.ReLU())


class Pairwise(CardModel):
    def __init__(self, spec: ModelSpec) -> None:
        within = spec.kind != "pair_cross"
        cross = spec.kind != "pair_within"
        pair_width = max(1, spec.latent // 2)
        super().__init__(spec, 2 * spec.latent + (2 * within + cross) * pair_width)
        self.within = _pair_mlp(spec.latent, pair_width) if within else None
        self.cross = _pair_mlp(spec.latent, pair_width) if cross else None
        if within:
            indices = torch.triu_indices(spec.hand_size, spec.hand_size, offset=1)
            self.register_buffer("within_left", indices[0], persistent=False)
            self.register_buffer("within_right", indices[1], persistent=False)

    def summarize(self, encoded: Tensor) -> Tensor:
        pieces = [encoded.sum(dim=2).flatten(1)]
        if self.within is not None:
            left = encoded.index_select(2, self.within_left)
            right = encoded.index_select(2, self.within_right)
            pair = torch.cat((left + right, (left - right).abs(), left * right), dim=-1)
            pieces.append(self.within(pair).mean(dim=2).flatten(1))
        if self.cross is not None:
            own = encoded[:, 0].unsqueeze(2)
            opponent = encoded[:, 1].unsqueeze(1)
            left, right = torch.broadcast_tensors(own, opponent)
            pair = torch.cat((left, right, left * right), dim=-1)
            pieces.append(self.cross(pair).mean(dim=(1, 2)))
        return torch.cat(pieces, dim=1)


class SetTransformer(CardModel):
    def __init__(self, spec: ModelSpec) -> None:
        super().__init__(spec, 2 * spec.latent)
        self.roles = nn.Parameter(torch.empty(1, 2, 1, spec.latent))
        nn.init.normal_(self.roles, std=0.02)
        self.interactions = nn.TransformerEncoderLayer(
            d_model=spec.latent,
            nhead=spec.heads,
            dim_feedforward=2 * spec.latent,
            dropout=spec.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

    def summarize(self, encoded: Tensor) -> Tensor:
        cards = (encoded + self.roles).flatten(1, 2)
        attended = self.interactions(cards).reshape_as(encoded)
        return attended.sum(dim=2).flatten(1)


def make_model(spec: ModelSpec) -> CardModel:
    match spec.kind:
        case "shared_flatten":
            return SharedFlatten(spec)
        case "deep_sets":
            return DeepSets(spec)
        case "pair_within" | "pair_cross" | "pair_both" | "residual_pairwise":
            return Pairwise(spec)
        case "set_transformer":
            return SetTransformer(spec)
        case _:
            raise ValueError(f"unknown initial-hand architecture: {spec.kind}")
