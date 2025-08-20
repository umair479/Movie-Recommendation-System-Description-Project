import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns

# ===============================
# 1. Load MovieLens 100K dataset
# ===============================
ratings = pd.read_csv(
    "archive/ml-100k/u.data",
    sep="\t",
    names=["user_id", "item_id", "rating", "timestamp"]
)
movies = pd.read_csv(
    "archive/ml-100k/u.item",
    sep="|",
    encoding="latin-1",
    names=["item_id", "title"] + [str(i) for i in range(22)]
)[["item_id", "title"]]

# Merge ratings with movie titles
data = pd.merge(ratings, movies, on="item_id")

# Create user-item rating matrix
user_item_matrix = data.pivot_table(index="user_id", columns="item_id", values="rating")

# ===============================
# 2. Train/Test Split
# ===============================
train, test = train_test_split(data, test_size=0.2, random_state=42)

train_matrix = train.pivot_table(index="user_id", columns="item_id", values="rating")
test_matrix = test.pivot_table(index="user_id", columns="item_id", values="rating")

# ===============================
# 3. User-based Collaborative Filtering
# ===============================
def user_based_cf(user_id, k=10, neighbors=30):
    # Compute similarity
    user_sim = cosine_similarity(train_matrix.fillna(0))
    user_sim = pd.DataFrame(user_sim, index=train_matrix.index, columns=train_matrix.index)

    # Find top neighbors
    similar_users = user_sim[user_id].sort_values(ascending=False)[1:neighbors+1]

    # Weighted average of neighbors' ratings
    weighted_ratings = train_matrix.loc[similar_users.index].T.dot(similar_users)
    weighted_ratings /= similar_users.sum()

    # Remove already seen movies
    seen_movies = train_matrix.loc[user_id].dropna().index
    recommendations = weighted_ratings.drop(seen_movies).sort_values(ascending=False).head(k)

    return movies[movies["item_id"].isin(recommendations.index)]["title"].tolist()

# ===============================
# 4. Item-based Collaborative Filtering
# ===============================
def item_based_cf(user_id, k=10):
    # Compute item similarity
    item_sim = cosine_similarity(train_matrix.fillna(0).T)
    item_sim = pd.DataFrame(item_sim, index=train_matrix.columns, columns=train_matrix.columns)

    user_ratings = train_matrix.loc[user_id].dropna()
    scores = {}
    for item, rating in user_ratings.items():
        similar_items = item_sim[item].sort_values(ascending=False)[1:11]
        for sim_item, sim_score in similar_items.items():
            if sim_item not in user_ratings.index:
                scores[sim_item] = scores.get(sim_item, 0) + sim_score * rating

    ranked_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]
    return movies[movies["item_id"].isin([i for i, _ in ranked_items])]["title"].tolist()

# ===============================
# 5. Matrix Factorization (SVD)
# ===============================
def svd_recommender(user_id, k=10, n_components=50):
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    matrix_filled = train_matrix.fillna(0)
    svd_matrix = svd.fit_transform(matrix_filled)

    reconstructed = np.dot(svd_matrix, svd.components_)
    preds = pd.DataFrame(reconstructed, index=matrix_filled.index, columns=matrix_filled.columns)

    seen_movies = train_matrix.loc[user_id].dropna().index
    recommendations = preds.loc[user_id].drop(seen_movies).sort_values(ascending=False).head(k)

    return movies[movies["item_id"].isin(recommendations.index)]["title"].tolist()

# ===============================
# 6. Evaluation: Precision@K
# ===============================
def precision_at_k(model_func, k=10, sample_users=50):
    precisions = []
    for user_id in np.random.choice(test_matrix.index, sample_users, replace=False):
        recs = model_func(user_id, k=k)
        if not recs:
            continue
        relevant = test_matrix.loc[user_id].dropna()
        relevant_movies = set(movies[movies["item_id"].isin(relevant.index) & (relevant >= 4)].title)
        hit_count = len([m for m in recs if m in relevant_movies])
        precisions.append(hit_count / k)
    return np.mean(precisions)

# ===============================
# 7. Visualization
# ===============================
def visualize_precision():
    models = {
        "User-CF": lambda u, k: user_based_cf(u, k),
        "Item-CF": lambda u, k: item_based_cf(u, k),
        "SVD": lambda u, k: svd_recommender(u, k)
    }
    ks = [5, 10, 20]
    results = {}
    for model_name, model_func in models.items():
        scores = []
        for k in ks:
            score = precision_at_k(model_func, k=k, sample_users=30)
            scores.append(score)
        results[model_name] = scores

    df = pd.DataFrame(results, index=ks)
    sns.set(style="whitegrid")
    df.plot(kind="bar", figsize=(8, 5))
    plt.title("Precision@K for Different Models")
    plt.xlabel("K")
    plt.ylabel("Precision")
    plt.xticks(rotation=0)
    plt.legend(title="Model")
    plt.show()

# ===============================
# 8. Run Demo
# ===============================
if __name__ == "__main__":
    user_id = 42
    print("User-based CF Recommendations:")
    print(user_based_cf(user_id, k=10))
    print("\nItem-based CF Recommendations:")
    print(item_based_cf(user_id, k=10))
    print("\nSVD Recommendations:")
    print(svd_recommender(user_id, k=10))

    print("\nEvaluating Precision@K ...")
    visualize_precision()
