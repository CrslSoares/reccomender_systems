import numpy as np

import recsys as rs

P = rs.load_pack("data")
R, A = P["R"], P["A"]
H = rs.build_item_profiles(A)
R_train, test = rs.train_test_split(R, P["split_seed"])
means = rs.user_means(R_train)
n_users, n_items = R_train.shape
print(f"{n_users} users, {n_items} hotels, {len(test)} hidden ratings")

# baseline vs collaborative filtering
pred_mean = lambda u, j: means[u]
pred_uu = lambda u, j: rs.predict_user_user(R_train, means, u, j)
pred_ii = lambda u, j: rs.predict_item_item(R_train, means, u, j)

print("\nRMSE")
print(f"user mean : {rs.rmse(test, pred_mean):.3f}")
print(f"user-user : {rs.rmse(test, pred_uu):.3f}")
print(f"item-item : {rs.rmse(test, pred_ii):.3f}")

# user-user: effect of min_common
print("\nuser-user, min_common")
for mc in [1, 2, 3, 5]:
    # TODO: RMSE of predict_user_user with min_common=mc
    # Use a lambda function to pass the min_common parameter to predict_user_user.
    value = rs.rmse(
        test,
        lambda u, j: rs.predict_user_user(
            R_train, means, u, j, min_common=mc
        ),
    )
    print(f"{mc} : {value:.3f}")

# user-user: effect of the threshold
print("\nuser-user, threshold")
for th in [-1.0, 0.0, 0.3, 0.6]:
    # TODO: RMSE of predict_user_user
    # with threshold=th
    # Use a lambda function to pass the threshold parameter to predict_user_user.
    value = rs.rmse(
        test,
        lambda u, j: rs.predict_user_user(
            R_train, means, u, j, threshold=th
        ),
    )
    print(f"{th} : {value:.3f}")

# top-5 recommendations
print("\ntop-5")
rec_uu = lambda u, k: rs.recommend_from_predictor(R_train, u, pred_uu, k)
rec_ii = lambda u, k: rs.recommend_from_predictor(R_train, u, pred_ii, k)
rec_cb = lambda u, k: [j for j, _ in rs.recommend_content(R_train, H, u, k)]
for name, rec in [("content-based", rec_cb), ("user-user", rec_uu), ("item-item", rec_ii)]:
    p = rs.precision_at_k(test, rec, k=5)
    c = rs.coverage(rec, n_users, n_items, k=5)
    print(f"{name:14s} precision@5 = {p:.3f}  coverage = {c:.2f}")
