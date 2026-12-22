"""Analytics tests (need plotly; skipped automatically if it is not installed)."""
import pytest

from src import config
from src.preprocessing import load_csv

px = pytest.importorskip("plotly.express")


def test_filters_and_observations():
    from src import analytics
    df = load_csv(config.ANALYTICS_DATA_CSV)
    flats = analytics.apply_filters(df, property_types=["flat"])
    assert set(flats["property_type"]) == {"flat"}
    assert analytics.apply_filters(df, sectors=["sector 102"])["sector"].eq("sector 102").all()
    assert analytics.observations(df)                      # non-empty for the full data
    assert analytics.observations(df.head(0)) == []        # empty selection -> no claims


def test_all_figures_build():
    from src import analytics
    df = load_csv(config.ANALYTICS_DATA_CSV)
    for fig in (analytics.sector_price_per_sqft_bar(df), analytics.sector_map(df),
                analytics.area_vs_price(df, "flat"), analytics.flat_vs_house_box(df),
                analytics.bhk_pie(df), analytics.bhk_pie(df, "sector 102"), analytics.bhk_by_sector_bar(df),
                analytics.bhk_price_box(df), analytics.price_distribution(df)):
        assert fig is not None
