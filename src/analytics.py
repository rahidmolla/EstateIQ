"""
Market analytics: Plotly figures + data-driven observations.

ORIGINAL CHARTS (from '2_Analysis App.py' and data-visualization.ipynb), kept:
  sector map (price_per_sqft colour, built_up_area size), word cloud,
  area-vs-price scatter coloured by bedRoom, BHK pie (overall / per sector),
  BHK price box plot (bedRoom <= 4), price distribution flat vs house.
NEW: sector bar chart, flat-vs-house box, BHK-by-sector bars, filters, and
     observations() which only states numbers computed from the data shown.

Units: price is in Crores, price_per_sqft in Rupees per sq.ft.
"""
import pandas as pd
import plotly.express as px

REQUIRED_COLUMNS = ["property_type", "sector", "price", "price_per_sqft", "bedRoom",
                    "built_up_area", "latitude", "longitude"]
MIN_LISTINGS_FOR_RANKING = 5     # sectors with fewer listings are not ranked (avoids 1-listing "winners")


def apply_filters(df, sectors=None, property_types=None):
    """Filter by sector and property type (empty selection = no filter)."""
    out = df
    if sectors:
        out = out[out["sector"].isin(sectors)]
    if property_types:
        out = out[out["property_type"].isin(property_types)]
    return out


def sector_summary(df):
    """Original: groupby('sector').mean()[[price, price_per_sqft, built_up_area, lat, lon]]."""
    group_df = df.groupby("sector")[["price", "price_per_sqft", "built_up_area", "latitude", "longitude"]].mean()
    group_df["listings"] = df.groupby("sector").size()
    return group_df


# ------------------------------------------------------------------ figures --
def sector_price_per_sqft_bar(df, top_n=20):
    summary = sector_summary(df)
    summary = summary[summary["listings"] >= MIN_LISTINGS_FOR_RANKING]
    summary = summary.sort_values("price_per_sqft", ascending=False).head(top_n).reset_index()
    fig = px.bar(summary, x="sector", y="price_per_sqft", color="price_per_sqft",
                 color_continuous_scale="Tealgrn", hover_data={"listings": True, "price_per_sqft": ":,.0f"},
                 labels={"price_per_sqft": "Avg price per sq.ft. (₹)", "sector": ""},
                 title=f"Top {len(summary)} sectors by average price per sq.ft. (min. {MIN_LISTINGS_FOR_RANKING} listings)")
    fig.update_layout(coloraxis_showscale=False, xaxis_tickangle=-45, margin=dict(t=60, b=10))
    return fig


def sector_map(df):
    """Original map: one bubble per sector (mean values)."""
    group_df = sector_summary(df)
    fig = px.scatter_map(
        group_df.reset_index(), lat="latitude", lon="longitude", color="price_per_sqft",
        size="built_up_area", color_continuous_scale=px.colors.cyclical.IceFire, zoom=10,
        map_style="open-street-map", hover_name="sector",
        hover_data={"price_per_sqft": ":,.0f", "price": ":.2f", "listings": True,
                    "latitude": False, "longitude": False, "built_up_area": ":,.0f"},
        labels={"price_per_sqft": "₹ / sq.ft."}, height=620)
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
    return fig


def area_vs_price(df, property_type):
    return px.scatter(df[df["property_type"] == property_type], x="built_up_area", y="price",
                      color="bedRoom", title=f"Area vs price ({property_type}s)",
                      labels={"built_up_area": "Built-up area (sq.ft.)", "price": "Price (Cr)", "bedRoom": "BHK"},
                      hover_data=["sector"])


def flat_vs_house_box(df):
    return px.box(df, x="property_type", y="price", color="property_type",
                  points="outliers", title="Flat vs house: price distribution",
                  labels={"price": "Price (Cr)", "property_type": ""}).update_layout(showlegend=False)


def bhk_pie(df, sector="overall"):
    data = df if sector == "overall" else df[df["sector"] == sector]
    return px.pie(data, names="bedRoom", hole=0.35,
                  title=f"BHK distribution ({sector}, {len(data):,} listings)")


def bhk_by_sector_bar(df, top_n=15):
    """Share of each BHK in the sectors with the most listings."""
    top_sectors = df["sector"].value_counts().head(top_n).index
    counts = (df[df["sector"].isin(top_sectors)].groupby(["sector", "bedRoom"]).size()
              .reset_index(name="listings"))
    counts["bedRoom"] = counts["bedRoom"].astype(int).astype(str) + " BHK"   # categorical colours
    return px.bar(counts, x="sector", y="listings", color="bedRoom", barmode="stack",
                  title=f"BHK mix in the {len(top_sectors)} sectors with most listings",
                  labels={"listings": "Listings", "sector": "", "bedRoom": "BHK"}
                  ).update_layout(xaxis_tickangle=-45)


def bhk_price_box(df):
    """Original: bedRoom <= 4 only."""
    return px.box(df[df["bedRoom"] <= 4], x="bedRoom", y="price", title="BHK price range (up to 4 BHK)",
                  labels={"bedRoom": "BHK", "price": "Price (Cr)"})


def price_distribution(df):
    """Replaces seaborn's deprecated distplot with a Plotly density histogram (same idea)."""
    return px.histogram(df, x="price", color="property_type", histnorm="probability density",
                        barmode="overlay", opacity=0.6, nbins=60, marginal="box",
                        title="Price distribution: flats vs houses",
                        labels={"price": "Price (Cr)"})


def feature_wordcloud(feature_text, background="white"):
    """Original word cloud (stopwords={'s'}, min_font_size=10). Returns a matplotlib figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from wordcloud import WordCloud

    cloud = WordCloud(width=800, height=800, background_color=background,
                      stopwords=set(["s"]), min_font_size=10).generate(feature_text)
    fig = plt.figure(figsize=(8, 8), facecolor=None)
    plt.imshow(cloud, interpolation="bilinear")
    plt.axis("off")
    plt.tight_layout(pad=0)
    return fig


# ------------------------------------------------------------ observations --
def observations(df):
    """
    Plain-language findings computed from the CURRENT (filtered) data.
    Nothing here is hard-coded: if a statement can't be computed it is skipped.
    """
    notes = []
    if df.empty:
        return notes

    summary = sector_summary(df)
    ranked = summary[summary["listings"] >= MIN_LISTINGS_FOR_RANKING]
    if len(ranked) >= 2:
        top = ranked["price_per_sqft"].idxmax()
        low = ranked["price_per_sqft"].idxmin()
        notes.append(
            f"Among sectors with at least {MIN_LISTINGS_FOR_RANKING} listings, **{top}** has the highest average price per sq.ft. "
            f"(₹{ranked.loc[top, 'price_per_sqft']:,.0f}) and **{low}** the lowest (₹{ranked.loc[low, 'price_per_sqft']:,.0f}).")

    by_type = df.groupby("property_type")["price"].median()
    if {"flat", "house"} <= set(by_type.index):
        notes.append(f"Median price: flats ₹{by_type['flat']:.2f} Cr vs houses ₹{by_type['house']:.2f} Cr.")

    if df["bedRoom"].nunique() > 1:
        corr = df["built_up_area"].corr(df["price"])
        notes.append(f"Built-up area and price have a correlation of {corr:.2f} in this selection.")
        common = df["bedRoom"].value_counts().idxmax()
        share = (df["bedRoom"] == common).mean() * 100
        notes.append(f"The most common size is **{int(common)} BHK** ({share:.0f}% of listings).")

    skew = df["price"].mean() / df["price"].median()
    if skew > 1.1:
        notes.append(f"The mean price (₹{df['price'].mean():.2f} Cr) is above the median (₹{df['price'].median():.2f} Cr): "
                     "a few expensive listings pull the average up.")
    return notes
