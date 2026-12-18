"""Complete the functions marked TODO.

R: ratings (users x hotels), NaN = not rated
A: raw hotel attributes: sea, city, pool, family, business, stars, price
H: hotel profiles (A scaled to [0, 1])
means: mean rating given by each user
Users and hotels are identified by their index.
"""
import csv
import os

import numpy as np

FEATURES = ["sea", "city", "pool", "family", "business", "stars", "price"]
SPLIT_SEED = 42 


def load_pack(folder="data"):
    with open(os.path.join(folder, "hotels.csv"), newline="", encoding="utf-8") as f:
        hotels = list(csv.DictReader(f))
    with open(os.path.join(folder, "ratings.csv"), newline="", encoding="utf-8") as f:
        ratings = list(csv.DictReader(f))

    hotel_ids = [h["hotel_id"] for h in hotels]
    user_ids = sorted({r["user_id"] for r in ratings})
    h_index = {h: i for i, h in enumerate(hotel_ids)}
    u_index = {u: i for i, u in enumerate(user_ids)}

    A = np.array([[float(h[c]) for c in FEATURES] for h in hotels])
    R = np.full((len(user_ids), len(hotel_ids)), np.nan)
    for r in ratings:
        R[u_index[r["user_id"]], h_index[r["hotel_id"]]] = float(r["rating"])

    return {
        "A": A,
        "R": R,
        "names": [h["name"] for h in hotels],
        "descriptions": [h["description"] for h in hotels],
        "user_ids": user_ids,
        "split_seed": SPLIT_SEED,
    }


def train_test_split(R, seed, frac=0.2):
    """Hide about 20% of each user's ratings.
    Returns (R_train, test) with test = [(u, j, rating), ...]."""
    rng = np.random.default_rng(seed)
    R_train = R.copy()
    test = []
    for u in range(R.shape[0]):
        rated = np.where(~np.isnan(R[u]))[0]
        n_test = min(int(round(frac * len(rated))), len(rated) - 4)
        if n_test <= 0:
            continue
        picked = rng.choice(rated, size=n_test, replace=False)
        for j in sorted(int(x) for x in picked):
            R_train[u, j] = np.nan
            test.append((u, j, float(R[u, j])))
    return R_train, test


def recommend_from_predictor(R, u, predict_fn, k=5):
    """Top-k unrated hotels of user u, ranked by predict_fn(u, j)."""
    unrated = np.where(np.isnan(R[u]))[0]
    scored = [(j, round(float(predict_fn(u, int(j))), 9)) for j in unrated]
    scored.sort(key=lambda t: (-t[1], t[0]))
    return [int(j) for j, _ in scored[:k]]


def build_item_profiles(A):
    """Hotel profiles: binary columns unchanged, stars scaled from 1..5,
    price scaled with the min and max price of the dataset."""
    H = A.astype(float).copy()
    H[:, 5] = min_max_scale(A[:, 5], 1, 5)
    H[:, 6] = min_max_scale(A[:, 6])
    return H


def coverage(recommend_fn, n_users, n_items, k=5):
    """Fraction of the hotels that appear in at least one top-k list."""
    seen = set()
    for u in range(n_users):
        seen.update(recommend_fn(u, k))
    return len(seen) / n_items


# part A: content-based filtering
def min_max_scale(x, x_min=None, x_max=None):
    """Scale the values of x to [0, 1].
    If x_max == x_min, return an array of zeros.
    """
    # TODO: write your code here
    # Converts the input array x to a NumPy array of type float for numerical operations.
    x = np.asarray(x, dtype=float)
    if x_min is None:
        x_min = x.min()
    if x_max is None:
        x_max = x.max()
    if x_max == x_min:
        return np.zeros_like(x, dtype=float)
    return (x - x_min) / (x_max - x_min)


def cosine(x, y):
    """Cosine similarity of x and y. Returns 0.0 if x or y is the zero vector."""
    # TODO: write your code here
    #[x \cdot y = \sum x_i y_i]
    dot_product = np.dot(x, y)
    # Calculates the length (Euclidean norm) of each vector.
    norm_x = np.linalg.norm(x)
    norm_y = np.linalg.norm(y)
    # Returns 0.0 when either vector has no magnitude, avoiding division by zero.
    if norm_x == 0 or norm_y == 0:
        return 0.0
    return dot_product / (norm_x * norm_y)


def build_user_profile(R, H, u, like_threshold=4):
    """Mean profile of the hotels rated >= like_threshold by user u.
    Returns None if there is no such hotel."""
    # TODO: write your code here
    # if R[u] is [1, 5, 3, 4] and like_threshold is 4, the result is [1, 3].
    liked_hotels_indices = np.where(R[u] >= like_threshold)[0]
    # If the user has not liked any hotel, the function cannot create a profile, so it returns None.
    if liked_hotels_indices.size == 0:
        return None
    # Retrieves the feature profiles of the liked hotels. H could contain values such as location, price category, or facilities.
    liked_profiles = H[liked_hotels_indices]
    user_profile = np.mean(liked_profiles, axis=0)
    return user_profile


def recommend_content(R, H, u, k=5, like_threshold=4):
    """Top-k hotels not yet rated by u, ranked by cosine(user profile, hotel profile).
    Returns [(hotel, score), ...], best first, ties by lower index.
    Returns [] if u has no profile."""
    # TODO: write your code here
    user_profile = build_user_profile(R, H, u, like_threshold)
    if user_profile is None:
        return []
    # Finds hotels that have no rating for this user. np.isnan identifies NaN values as unrated.
    unrated_hotels_indices = np.where(np.isnan(R[u]))[0]
    scored_hotels = []
    # Computes the cosine similarity between the user's profile and each unrated hotel's profile, storing the results in scored_hotels.
    for j in unrated_hotels_indices:
        score = cosine(user_profile, H[j])
        scored_hotels.append((j, score))
    scored_hotels.sort(key=lambda x: (-x[1], x[0]))
    return scored_hotels[:k]


# part B: collaborative filtering
def user_means(R):
    """Mean rating given by each user, NaN ignored. Shape (n_users,)."""
    # TODO: write your code here
    means = np.nanmean(R, axis=1)
    return means


def centered_sim_users(R, means, u, v, min_common=2):
    """Centered cosine between users u and v, on the hotels both rated.
    Each rating is centered with the mean of its user (over all their ratings).
    Returns 0.0 if fewer than min_common hotels are shared,
    or if one of the two centered vectors is zero."""
    # TODO: write your code here
    # Retrieves the ratings of users u and v from the ratings matrix R.
    u_ratings = R[u]
    v_ratings = R[v]
    # Identifies the indices of hotels that both users have rated, ensuring that NaN values (unrated hotels) are excluded from the comparison.
    common_indices = np.logical_and(~np.isnan(u_ratings), ~np.isnan(v_ratings))
    # Checks if the number of commonly rated hotels is less than the specified minimum (min_common). If so, it returns a similarity score of 0.0, indicating insufficient data for a reliable similarity calculation.
    if np.sum(common_indices) < min_common:
        return 0.0
    # Centers the ratings of both users by subtracting their respective mean ratings (from the means array) from their ratings for the commonly rated hotels. This normalization step ensures that the similarity measure accounts for individual user biases in rating scales.
    u_centered = u_ratings[common_indices] - means[u]
    v_centered = v_ratings[common_indices] - means[v]
    # Follows the formula for cosine similarity, which is the dot product of the centered rating vectors divided by the product of their magnitudes (norms). This yields a similarity score that reflects how similarly the two users rate the same hotels, adjusted for their individual rating tendencies.
    dot_product = np.dot(u_centered, v_centered)
    norm_u = np.linalg.norm(u_centered)
    norm_v = np.linalg.norm(v_centered)
    if norm_u == 0 or norm_v == 0:
        return 0.0
    return dot_product / (norm_u * norm_v)


def predict_user_user(R, means, u, j, threshold=0.0, min_common=2):
    """Predicted rating of user u for hotel j.
    D = users d != u who rated j with sim(u, d) > threshold.
    Prediction = sum(sim * R[d, j]) / sum(sim) over D.
    Returns means[u] if D is empty or if abs(sum(sim)) < 1e-12.
    """
    # TODO: write your code here
    num, den = 0.0, 0.0
    # Iterates through all users in the ratings matrix R to find those who have rated hotel j and are not the target user u.
    for d in range(R.shape[0]):
        if d == u or np.isnan(R[d, j]):
            continue
        s = centered_sim_users(R, means, u, d, min_common)
        # If the similarity score s exceeds the specified threshold, it contributes to the prediction calculation. The numerator accumulates the product of the similarity score and the rating given by user d for hotel j, while the denominator accumulates the similarity scores themselves.
        if s > threshold:
            num += s * R[d, j]
            den += s
    # After processing all users, the function checks if the denominator is sufficiently large (greater than or equal to 1e-12) to avoid division by zero. If it is, the predicted rating is calculated as the ratio of the numerator to the denominator. If not, it returns the mean rating of user u as a fallback prediction.
    return num / den if abs(den) >= 1e-12 else float(means[u])


def adjusted_sim_items(R, means, j, k, min_common=2):
    """Adjusted cosine between hotels j and k, on the users who rated both.
    Each rating is centered with the mean of the user who gave it.
    Returns 0.0 if fewer than min_common users rated both,
    or if one of the two centered vectors is zero."""
    # TODO: write your code here
    # Retrieves the indices of users who have rated both hotels j and k, ensuring that NaN values (unrated hotels) are excluded from the comparison.
    common_users = np.where(~np.isnan(R[:, j]) & ~np.isnan(R[:, k]))[0]
    if len(common_users) < min_common:
        return 0.0
    # Centers the ratings of both hotels by subtracting the mean rating of each user (from the means array) from their ratings for hotels j and k. This normalization step ensures that the similarity measure accounts for individual user biases in rating scales.
    j_centered = R[common_users, j] - means[common_users]
    k_centered = R[common_users, k] - means[common_users]
    dot_product = np.dot(j_centered, k_centered)
    # Follows the formula for adjusted cosine similarity, which is the dot product of the centered rating vectors divided by the product of their magnitudes (norms). This yields a similarity score that reflects how similarly the two hotels are rated by users, adjusted for individual user biases in rating scales.
    norm_j = np.linalg.norm(j_centered)
    norm_k = np.linalg.norm(k_centered)
    if norm_j == 0 or norm_k == 0:
        return 0.0
    return dot_product / (norm_j * norm_k)


def predict_item_item(R, means, u, j, threshold=0.0, min_common=2):
    """Predicted rating of user u for hotel j.
    S = hotels k != j rated by u with sim(j, k) > threshold.
    Prediction = sum(sim * R[u, k]) / sum(sim) over S.
    Returns means[u] if S is empty or if abs(sum(sim)) < 1e-12.
    """
    # TODO: write your code here
    # Follows the same logic as predict_user_user, but instead of iterating over users, it iterates over hotels rated by user u. It calculates the adjusted cosine similarity between hotel j and each hotel k rated by user u, accumulating the weighted ratings and similarities to compute the predicted rating for hotel j.
    num, den = 0.0, 0.0
    for k in range(R.shape[1]):
        if k == j or np.isnan(R[u, k]):
            continue
        s = adjusted_sim_items(R, means, j, k, min_common)
        if s > threshold:
            num += s * R[u, k]
            den += s
    return num / den if abs(den) >= 1e-12 else float(means[u])


def predict_user_user_buggy(R, means, u, j, threshold=0.0, min_common=2):
    """Contains two bugs."""
    num, den = 0.0, 0.0
    for d in range(R.shape[0]):
        if d == u or np.isnan(R[d, j]):
            continue
        s = centered_sim_users(R, means, u, d, min_common)
        if abs(s) > threshold:
            num += s * (R[d, j] - means[d])
            den += s
    return num / den if den > 0 else float(means[u])


# part C: evaluation
def rmse(test, predict_fn):
    """Root mean squared error of predict_fn(u, j) on test = [(u, j, rating), ...]."""
    # TODO: write your code here
    squared_errors = []
    # Iterates through each entry in the test set, which consists of tuples containing user index u, hotel index j, and the actual rating. For each entry, it calls the provided prediction function predict_fn to obtain the predicted rating for user u and hotel j.
    for u, j, rating in test:
        predicted_rating = predict_fn(u, j)
        squared_errors.append((predicted_rating - rating) ** 2)
    # Computes the mean of the squared errors and then takes the square root to obtain the RMSE value, which quantifies the average magnitude of prediction errors in the same units as the ratings.
    mse = np.mean(squared_errors)
    rmse_value = np.sqrt(mse)
    return rmse_value


def precision_at_k(test, recommend_fn, k=5, like_threshold=4):
    """Mean precision@k over users who have at least one
    hidden hotel rated >= like_threshold.

    recommend_fn(u, k) returns the recommended hotel indices.
    Users without relevant hidden hotels are excluded.
    """
    # TODO: write your code here
    precisions = []
    # Groups the test data by user, creating a dictionary where each key is a user index and the corresponding value is a list of tuples containing hotel indices and their ratings. This allows for efficient access to the hidden ratings for each user.
    user_hidden_ratings = {}
    for u, j, rating in test:
        if u not in user_hidden_ratings:
            user_hidden_ratings[u] = []
        user_hidden_ratings[u].append((j, rating))
    # Iterates through each user in the grouped test data. For each user, it identifies the hotels that are considered relevant (i.e., those with ratings greater than or equal to the like_threshold). If the user has at least one relevant hidden hotel, it calls the recommend_fn to obtain the top-k recommended hotels for that user. It then calculates the precision by counting how many of the recommended hotels are relevant and dividing by k. The precision values are collected for all users with relevant hidden hotels.
    for u, hidden_ratings in user_hidden_ratings.items():
        relevant_hotels = {j for j, rating in hidden_ratings if rating >= like_threshold}
        if not relevant_hotels:
            continue
        recommended_hotels = recommend_fn(u, k)
        num_relevant_recommended = sum(1 for j in recommended_hotels if j in relevant_hotels)
        precision = num_relevant_recommended / k
        precisions.append(precision)
    # Computes the mean of the precision values collected for all users with relevant hidden hotels, providing an overall measure of the recommendation system's accuracy in suggesting relevant hotels.
    return np.mean(precisions) if precisions else 0.0
