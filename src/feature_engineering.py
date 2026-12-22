"""
Feature engineering helpers.

ORIGINAL LOGIC copied from the notebooks (functions unchanged):
  - categorize_luxury / categorize_floor  -> feature-selection.ipynb
  - map_furnishing_type                   -> model-selection.ipynb (cell 4)
These bin raw numbers into the categories the model was trained on.
"""


def categorize_luxury(score):
    """luxury_score (0-175) -> 'Low' / 'Medium' / 'High'. (original)"""
    if 0 <= score < 50:
        return "Low"
    elif 50 <= score < 150:
        return "Medium"
    elif 150 <= score <= 175:
        return "High"
    else:
        return None


def categorize_floor(floor):
    """floorNum -> 'Low Floor' / 'Mid Floor' / 'High Floor'. (original)"""
    if 0 <= floor <= 2:
        return "Low Floor"
    elif 3 <= floor <= 10:
        return "Mid Floor"
    elif 11 <= floor <= 51:
        return "High Floor"
    else:
        return None


# 0 -> unfurnished, 1 -> semifurnished, 2 -> furnished   (original mapping)
FURNISHING_MAP = {0.0: "unfurnished", 1.0: "semifurnished", 2.0: "furnished"}


def map_furnishing_type(df):
    """Replace numeric furnishing codes with text labels, exactly as in the notebook."""
    df = df.copy()
    df["furnishing_type"] = df["furnishing_type"].replace(FURNISHING_MAP)
    return df
