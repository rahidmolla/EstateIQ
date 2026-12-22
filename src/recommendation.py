"""
Property recommendation system.

ORIGINAL METHODOLOGY (recommender-system.ipynb), kept as is:
  sim1 = cosine( TF-IDF(facilities text) )                       <- what amenities
  sim2 = cosine( StandardScaler( one-hot + numbers from PriceDetails ) )  <- structure
  sim3 = cosine( StandardScaler( distance to nearby places ) )   <- location
  score = w1*sim1 + w2*sim2 + w3*sim3   -> top-N most similar properties

build_artifacts() recreates the three matrices from datasets/appartments.csv.
The original pickles were checked against it and match (see tests/).
NEW CODE: saving/loading as .npz (pickles of pandas objects break across pandas
versions - the original location_distance.pkl no longer loads), component scores
in the output, a radius search with decimal distances.
"""
import ast
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

from src import config
from src.preprocessing import (DataLoadError, distance_to_meters, extract_list,
                               load_csv, parse_price_details)

# Value used by the original notebook for "this property has no distance to that place".
MISSING_DISTANCE_METERS = 54000

BHK_CONFIGS = ["1 BHK", "2 BHK", "3 BHK", "4 BHK", "5 BHK", "6 BHK", "1 RK", "Land"]


@dataclass
class Recommender:
    names: list                 # property names (row order of every matrix)
    sim_facilities: np.ndarray  # cosine_sim1
    sim_structured: np.ndarray  # cosine_sim2
    sim_location: np.ndarray    # cosine_sim3
    location_names: list        # columns of the distance table
    distance_meters: np.ndarray # raw distances (rows = properties)

    def location_df(self):
        return pd.DataFrame(self.distance_meters, index=self.names, columns=self.location_names)


# ----------------------------------------------------------------- building --
def load_apartments(path=config.APARTMENTS_CSV):
    # original: .drop(22)  (row 22 is a broken record in the scraped data)
    df = load_csv(path, required_columns=["PropertyName", "TopFacilities", "LocationAdvantages", "PriceDetails"])
    return df.drop(22).reset_index(drop=True) if len(df) > 22 else df


def build_facilities_similarity(df):
    """TF-IDF on facilities text -> cosine similarity (cosine_sim1)."""
    facilities = df["TopFacilities"].apply(extract_list)
    facilities_text = facilities.apply(" ".join)
    tfidf_vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf_matrix = tfidf_vectorizer.fit_transform(facilities_text)
    return cosine_similarity(tfidf_matrix, tfidf_matrix)


def build_structured_similarity(df):
    """PriceDetails -> numbers + one-hot -> StandardScaler -> cosine similarity (cosine_sim2)."""
    rows = []
    for _, row in df.iterrows():
        features = parse_price_details(row["PriceDetails"])
        new_row = {"PropertyName": row["PropertyName"]}
        for config_name in BHK_CONFIGS:
            new_row[f"building type_{config_name}"] = features.get(f"building type_{config_name}")
            new_row[f"area low {config_name}"] = features.get(f"area low {config_name}")
            new_row[f"area high {config_name}"] = features.get(f"area high {config_name}")
            new_row[f"price low {config_name}"] = features.get(f"price low {config_name}")
            new_row[f"price high {config_name}"] = features.get(f"price high {config_name}")
        rows.append(new_row)
    refined = pd.DataFrame(rows).set_index("PropertyName")
    refined["building type_Land"] = refined["building type_Land"].replace({"": "Land"})

    # NOTE: newer pandas stores text as 'str', older as 'object' - select both.
    categorical_columns = refined.select_dtypes(include=["object", "string"]).columns.tolist()
    ohe_df = pd.get_dummies(refined, columns=categorical_columns, drop_first=True)
    ohe_df = ohe_df.astype(float).fillna(0)
    scaled = StandardScaler().fit_transform(ohe_df)
    return cosine_similarity(scaled)


def build_location_tables(df):
    """Distances to nearby places -> raw table + cosine similarity (cosine_sim3)."""
    location_matrix = {}
    for index, row in df.iterrows():
        distances = {}
        for location, distance in ast.literal_eval(row["LocationAdvantages"]).items():
            distances[location] = distance_to_meters(distance)
        location_matrix[index] = distances
    location_df = pd.DataFrame.from_dict(location_matrix, orient="index")
    location_df.index = df["PropertyName"]
    location_df = location_df.fillna(MISSING_DISTANCE_METERS)       # original choice
    normalized = StandardScaler().fit_transform(location_df)
    return location_df, cosine_similarity(normalized)


def build_recommender(path=config.APARTMENTS_CSV):
    df = load_apartments(path)
    location_df, sim3 = build_location_tables(df)
    return Recommender(
        names=df["PropertyName"].tolist(),
        sim_facilities=build_facilities_similarity(df),
        sim_structured=build_structured_similarity(df),
        sim_location=sim3,
        location_names=location_df.columns.tolist(),
        distance_meters=location_df.to_numpy(dtype=float),
    )


def save_recommender(rec, path=config.RECOMMENDER_NPZ):
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(
        path, names=np.array(rec.names), sim1=rec.sim_facilities, sim2=rec.sim_structured,
        sim3=rec.sim_location, location_names=np.array(rec.location_names),
        distance_meters=rec.distance_meters)


def load_recommender(path=config.RECOMMENDER_NPZ):
    if not path.exists():
        raise DataLoadError(f"'{path.name}' not found. Create it with:  python -m src.recommendation")
    try:
        with np.load(path, allow_pickle=False) as z:
            return Recommender(
                names=z["names"].tolist(), sim_facilities=z["sim1"], sim_structured=z["sim2"],
                sim_location=z["sim3"], location_names=z["location_names"].tolist(),
                distance_meters=z["distance_meters"])
    except Exception as exc:
        raise DataLoadError(f"Could not read {path.name}: {exc}") from exc


# ---------------------------------------------------------------- recommend --
def recommend_properties_with_scores(rec, property_name, top_n=5, weights=None):
    """
    Same logic as the original function: weighted sum of the three similarity
    matrices, sort, skip the property itself, return the top_n.
    NEW: returns the three component scores too, so the result can be explained.
    """
    if weights is None:
        weights = config.RECOMMENDER_WEIGHTS[config.DEFAULT_WEIGHTS_NAME]
    w1, w2, w3 = weights
    if property_name not in rec.names:
        raise KeyError(f"Unknown property: {property_name}")
    idx = rec.names.index(property_name)

    cosine_sim_matrix = w1 * rec.sim_facilities + w2 * rec.sim_structured + w3 * rec.sim_location
    sim_scores = list(enumerate(cosine_sim_matrix[idx]))
    sorted_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    top = [(i, s) for i, s in sorted_scores if i != idx][:top_n]   # skip the property itself

    top_indices = [i for i, _ in top]
    return pd.DataFrame({
        "PropertyName": [rec.names[i] for i in top_indices],
        "SimilarityScore": [s for _, s in top],
        "FacilitiesSim": rec.sim_facilities[idx, top_indices],
        "StructureSim": rec.sim_structured[idx, top_indices],
        "LocationSim": rec.sim_location[idx, top_indices],
    })


def properties_near_location(rec, location_name, radius_km):
    """
    Original logic: properties whose distance to `location_name` is below the
    radius. NEW: distance returned in km with 1 decimal (the original rounded to
    whole km, so anything under 500 m showed as '0 kms').
    Properties with no recorded distance hold the 54,000 m placeholder and are
    never returned for radii below 54 km.
    """
    if location_name not in rec.location_names:
        raise KeyError(f"Unknown location: {location_name}")
    column = rec.location_df()[location_name]
    result = column[column < radius_km * 1000].sort_values()
    return pd.DataFrame({"PropertyName": result.index, "DistanceKm": (result.values / 1000).round(1)})


def load_apartment_details(path=config.APARTMENTS_CSV):
    """Real fields from the source CSV for display (name, sub-name, link, price text)."""
    return load_apartments(path).set_index("PropertyName")


if __name__ == "__main__":
    recommender = build_recommender()
    save_recommender(recommender)
    print(f"Saved {config.RECOMMENDER_NPZ}  ({len(recommender.names)} properties, "
          f"{len(recommender.location_names)} locations)")
