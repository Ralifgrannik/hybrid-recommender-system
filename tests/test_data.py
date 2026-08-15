from pathlib import Path

from training.data import leave_one_out_split, load_movielens, positive_interactions

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_temporal_leave_one_out_uses_latest_event() -> None:
    ratings, _ = load_movielens(PROJECT_ROOT / "data" / "sample")
    positives = positive_interactions(ratings)
    train, test = leave_one_out_split(positives)

    assert len(test) == positives["userId"].nunique()
    for row in test.itertuples(index=False):
        user_train = train.loc[train["userId"] == row.userId]
        assert user_train["timestamp"].max() < row.timestamp
