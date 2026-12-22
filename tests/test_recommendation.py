"""Recommendation tests: matrices are valid, reproducible from the CSV, and results are sensible."""
import os
import pickle
from pathlib import Path

import numpy as np
import pytest

from src import config
from src.recommendation import (build_recommender, load_recommender, properties_near_location,
                                recommend_properties_with_scores)


def test_matrices_are_square_symmetric_with_unit_diagonal():
    rec = load_recommender()
    n = len(rec.names)
    for matrix in (rec.sim_facilities, rec.sim_structured, rec.sim_location):
        assert matrix.shape == (n, n)
        assert np.allclose(matrix, matrix.T)
        assert np.allclose(np.diag(matrix), 1.0)


def test_saved_artifact_equals_rebuild_from_csv():
    saved, rebuilt = load_recommender(), build_recommender()
    assert saved.names == rebuilt.names
    assert np.allclose(saved.sim_facilities, rebuilt.sim_facilities)
    assert np.allclose(saved.sim_structured, rebuilt.sim_structured)
    assert np.allclose(saved.sim_location, rebuilt.sim_location)


def test_matches_original_pickles_if_available():
    """Set ORIGINAL_PICKLES_DIR to real-estate-app-master/datasets to run this parity check."""
    folder = os.environ.get("ORIGINAL_PICKLES_DIR")
    if not folder or not Path(folder).exists():
        pytest.skip("original pickles not provided")
    rec = load_recommender()
    for k, matrix in enumerate((rec.sim_facilities, rec.sim_structured, rec.sim_location), start=1):
        original = pickle.load(open(Path(folder) / f"cosine_sim{k}.pkl", "rb"))
        assert np.allclose(matrix, original)


def test_top_five_recommendations_are_valid():
    rec = load_recommender()
    for weights in config.RECOMMENDER_WEIGHTS.values():
        result = recommend_properties_with_scores(rec, "DLF The Camellias", 5, weights)
        assert len(result) == 5
        assert "DLF The Camellias" not in result["PropertyName"].tolist()
        assert result["PropertyName"].is_unique
        assert result["SimilarityScore"].is_monotonic_decreasing


def test_every_property_can_be_recommended_from():
    rec = load_recommender()
    for name in rec.names:
        assert len(recommend_properties_with_scores(rec, name, 5)) == 5


def test_unknown_property_raises():
    with pytest.raises(KeyError):
        recommend_properties_with_scores(load_recommender(), "Not A Real Property")


def test_radius_search_respects_radius_and_order():
    rec = load_recommender()
    location = rec.location_names[0]
    for radius in (1, 5, 20):
        found = properties_near_location(rec, location, radius)
        assert (found["DistanceKm"] <= radius).all()
        assert found["DistanceKm"].is_monotonic_increasing
    assert len(properties_near_location(rec, location, 50)) >= len(properties_near_location(rec, location, 5))


def test_unknown_location_raises():
    with pytest.raises(KeyError):
        properties_near_location(load_recommender(), "Nowhere", 3)
