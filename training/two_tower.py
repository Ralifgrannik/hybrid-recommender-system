"""Optional PyTorch two-tower retrieval model.

Install the `deep` extra before running this module. The exported embeddings can
replace the ALS vectors while preserving the service's VectorIndex contract.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def train_two_tower(
    ratings_path: str | Path,
    output_path: str | Path,
    embedding_dim: int = 64,
    epochs: int = 5,
    seed: int = 42,
) -> Path:
    try:
        import torch
        from torch import nn
    except ImportError as error:
        raise RuntimeError("Install the 'deep' extra to train the two-tower model") from error

    ratings = pd.read_csv(ratings_path)
    ratings = ratings.loc[ratings["rating"] >= 3.5]
    user_ids = np.array(sorted(ratings["userId"].unique()), dtype=np.int64)
    item_ids = np.array(sorted(ratings["movieId"].unique()), dtype=np.int64)
    user_map = {value: index for index, value in enumerate(user_ids)}
    item_map = {value: index for index, value in enumerate(item_ids)}
    positive_users = ratings["userId"].map(user_map).to_numpy(dtype=np.int64)
    positive_items = ratings["movieId"].map(item_map).to_numpy(dtype=np.int64)
    rng = np.random.default_rng(seed)

    class TwoTower(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.users = nn.Embedding(len(user_ids), embedding_dim)
            self.items = nn.Embedding(len(item_ids), embedding_dim)

        def forward(self, users, items):
            user_vectors = nn.functional.normalize(self.users(users), dim=-1)
            item_vectors = nn.functional.normalize(self.items(items), dim=-1)
            return (user_vectors * item_vectors).sum(dim=-1)

    torch.manual_seed(seed)
    model = TwoTower()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    loss_function = nn.BCEWithLogitsLoss()
    users_tensor = torch.tensor(positive_users)
    items_tensor = torch.tensor(positive_items)

    for _ in range(epochs):
        negative_items = torch.tensor(rng.integers(0, len(item_ids), len(positive_items)))
        batch_users = torch.cat([users_tensor, users_tensor])
        batch_items = torch.cat([items_tensor, negative_items])
        labels = torch.cat([torch.ones(len(items_tensor)), torch.zeros(len(items_tensor))])
        optimizer.zero_grad()
        loss = loss_function(model(batch_users, batch_items), labels)
        loss.backward()
        optimizer.step()

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        user_ids=user_ids,
        item_ids=item_ids,
        user_factors=model.users.weight.detach().numpy().astype(np.float32),
        item_factors=model.items.weight.detach().numpy().astype(np.float32),
    )
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ratings", default="data/ml-latest-small/ratings.csv")
    parser.add_argument("--output", default="artifacts/two_tower_embeddings.npz")
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    print(train_two_tower(args.ratings, args.output, args.embedding_dim, args.epochs))


if __name__ == "__main__":
    main()
