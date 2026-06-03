# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.16.0
# ---

# %% [markdown]
# # MovieLens EDA
#
# Quick look at the rating/movie/tag tables before training the hybrid recommender.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

DATA = Path("../data")

ratings = pd.read_csv(DATA / "rating.csv")
movies = pd.read_csv(DATA / "movie.csv")
tags = pd.read_csv(DATA / "tag.csv")

print({"ratings": len(ratings), "movies": len(movies), "tags": len(tags)})
ratings.head()

# %% [markdown]
# ## Rating distribution

# %%
ax = sns.countplot(x="rating", data=ratings.sample(200_000, random_state=0))
ax.set_title("Rating distribution (200k sample)")
plt.show()

# %% [markdown]
# ## Activity per user and per movie
#
# Both axes are heavy-tailed — most users rate a handful of movies, and most
# movies have a handful of ratings. The collaborative filter applies activity
# thresholds (`min_user_ratings`, `min_item_ratings`) to keep the item-item
# similarity matrix tractable.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ratings.groupby("userId").size().clip(upper=500).hist(bins=40, ax=axes[0])
axes[0].set_title("Ratings per user (clipped)")
ratings.groupby("movieId").size().clip(upper=500).hist(bins=40, ax=axes[1])
axes[1].set_title("Ratings per movie (clipped)")
plt.show()

# %% [markdown]
# ## Genre coverage

# %%
genre_counts = (
    movies["genres"].fillna("(none)").str.split("|").explode().value_counts().head(15)
)
genre_counts.plot(kind="barh", figsize=(7, 5)).invert_yaxis()
plt.title("Top genres by movie count")
plt.show()

# %% [markdown]
# ## Tag corpus
#
# User tags add free-text context the content recommender can pick up via
# TF-IDF on top of the canonical genre list.

# %%
tags["tag"].str.lower().value_counts().head(20)
