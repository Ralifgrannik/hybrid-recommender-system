import numpy as np
from scipy import sparse

from recommender.als import ImplicitALS


def test_als_fits_and_excludes_seen_items() -> None:
    interactions = sparse.csr_matrix(
        np.array(
            [
                [1.0, 1.0, 0.0, 0.0],
                [0.0, 1.0, 1.0, 0.0],
                [0.0, 0.0, 1.0, 1.0],
            ]
        )
    )
    model = ImplicitALS(factors=3, iterations=3).fit(interactions)

    assert model.user_factors_.shape == (3, 3)
    assert model.item_factors_.shape == (4, 3)
    assert set(model.recommend(0, limit=2)).isdisjoint({0, 1})


def test_als_rejects_empty_interactions() -> None:
    matrix = sparse.csr_matrix((2, 3))
    try:
        ImplicitALS().fit(matrix)
    except ValueError as error:
        assert "positive event" in str(error)
    else:
        raise AssertionError("empty matrix should be rejected")
