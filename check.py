"""Unit tests. Usage: python check.py [A|B|C]"""
import sys

import numpy as np

import recsys as rs

PACK = "data"

# expected results on data
EXPECTED = {
    'probe': {'u': 3, 'j': 4, 'v': 7, 'k': 11},
    'H_price_col_sum': 19.921739130434784,
    'H_stars_col_sum': 22.25,
    'means_sum': 205.95686786553657,
    'profile_u': [0.1111111111111111, 0.8888888888888888, 0.0, 0.4444444444444444, 0.8888888888888888, 0.5277777777777778, 0.4753623188405797],
    'cb_top5': [5, 23, 10, 13, 18],
    'sim_users': 0.07669649888473679,
    'pred_uu': 1.5126341402978825,
    'sim_items': -0.876125320662894,
    'pred_ii': 2.980874573300543,
    'rmse_uu': 0.6372467714496967,
    'rmse_ii': 0.6738390807989304,
    'rmse_mean': 1.467557603449917,
}
nan = np.nan

R_TOY = np.array([[5, 4, nan, 1, nan],
                  [5, 5, 4, 1, 1],
                  [1, nan, 2, 5, 4],
                  [2, 1, nan, 4, 5]], dtype=float)
A_TOY = np.array([[1, 0, 1, 1, 0, 3, 80],
                  [1, 0, 1, 1, 0, 4, 140],
                  [1, 0, 0, 1, 0, 3, 110],
                  [0, 1, 0, 0, 1, 4, 200],
                  [0, 1, 0, 0, 1, 3, 170]], dtype=float)

results = []


def check(part, name, fn):
    try:
        ok, msg = fn()
    except NotImplementedError:
        ok, msg = False, "not implemented yet"
    except Exception as e:  # noqa: BLE001
        ok, msg = False, f"crashed: {type(e).__name__}: {e}"
    results.append((part, name, ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + ("" if ok else f"  -> {msg}"))


def close(a, b, tol=1e-2):
    return abs(float(a) - float(b)) <= tol


def eq(a, b, tol=1e-2, what=""):
    return (close(a, b, tol), f"{what} expected {b:.4g} but got {float(a):.4g}" if not close(a, b, tol) else "")

def test_no_mutation():
    A = A_TOY.copy()
    rs.build_item_profiles(A)
    return np.array_equal(A, A_TOY), "A was modified"



def partA():
    print("\nPart A: content-based filtering")
    check("A", "min_max_scale: [80,140,200] -> [0,0.5,1]",
          lambda: (np.allclose(rs.min_max_scale([80, 140, 200]), [0, .5, 1]), "wrong scaling"))
    check("A", "min_max_scale with a fixed range (stars 3 in 1..5 -> 0.5)",
          lambda: eq(rs.min_max_scale([3], 1, 5)[0], 0.5))
    check("A", "build_item_profiles: toy hotel H1 = (1,0,1,1,0,0.5,0)",
          lambda: (np.allclose(rs.build_item_profiles(A_TOY)[0], [1, 0, 1, 1, 0, .5, 0], atol=1e-2),
                   "profile of H1 is wrong"))
    check("A", "build_item_profiles does not modify A",
      test_no_mutation)
    check("A", "min-max: constant feature",
      lambda: (np.allclose(
          rs.min_max_scale(np.array([3., 3., 3.])),
          np.array([0., 0., 0.])),
          "constant feature must return zeros"))
    check("A", "cosine: cos(h1,h3) = 0.82",
          lambda: eq(rs.cosine(np.array([1, 0, 1, 1, 0, .5, 0]), np.array([1, 0, 0, 1, 0, .5, .25])), 0.82))
    check("A", "cosine: zero vector returns 0.0",
          lambda: (rs.cosine(np.zeros(3), np.ones(3)) == 0.0, "must return 0.0"))
    try:
        H = rs.build_item_profiles(A_TOY)
    except Exception:  # noqa: BLE001
        H = None
    check("A", "build_user_profile: Lea = (1,0,1,1,0,0.625,0.25)",
          lambda: (np.allclose(rs.build_user_profile(R_TOY, H, 0), [1, 0, 1, 1, 0, .625, .25], atol=1e-2),
                   "user profile is wrong (which items does Lea like?)"))
    check("A", "recommend_content: Lea -> H3 first (0.84) then H5 (0.16)",
          lambda: ((lambda r: (r[0][0] == 2 and r[1][0] == 4 and close(r[0][1], .84) and close(r[1][1], .16),
                               f"got {r}"))(rs.recommend_content(R_TOY, H, 0, k=2))))

    P, E = pack()
    if P is None:
        return
    Rtr, _ = rs.train_test_split(P["R"], P["split_seed"])
    try:
        Hp = rs.build_item_profiles(P["A"])
    except Exception:  # noqa: BLE001
        print("  (tests on your data skipped: min_max_scale or build_item_profiles not working yet)")
        return
    p = E["probe"]
    check("A", "your data: item profiles (price column)", lambda: eq(Hp[:, 6].sum(), E["H_price_col_sum"], 1e-2, "price column"))
    check("A", "your data: item profiles (stars column)", lambda: eq(Hp[:, 5].sum(), E["H_stars_col_sum"], 1e-2, "stars column"))
    check("A", "your data: user profile of the probe user",
          lambda: (np.allclose(rs.build_user_profile(Rtr, Hp, p["u"]), E["profile_u"], atol=1e-2), "profile differs"))
    check("A", "your data: top-5 content-based recommendations of the probe user",
          lambda: ([j for j, _ in rs.recommend_content(Rtr, Hp, p["u"], k=5)] == E["cb_top5"], "top-5 differs"))


def partB():
    print("\nPart B: collaborative filtering")
    try:
        m = rs.user_means(R_TOY)
    except Exception:  # noqa: BLE001
        m = np.array([10 / 3, 3.2, 3, 3])
    check("B", "user_means: Lea 3.33, Lina 3.2, Clement 3, Sara 3",
          lambda: (np.allclose(rs.user_means(R_TOY), [10 / 3, 3.2, 3, 3], atol=1e-2),
                   f"got {np.round(rs.user_means(R_TOY), 2)}"))
    check("B", "centered_sim_users(Lea, Sara) = -0.74",
          lambda: eq(rs.centered_sim_users(R_TOY, m, 0, 3), -0.74))
    check("B", "centered_sim_users(Lea, Lina) = 0.94",
          lambda: eq(rs.centered_sim_users(R_TOY, m, 0, 1), 0.94))
    check("B", "centered_sim_users(Lea, Clement) = -0.99",
          lambda: eq(rs.centered_sim_users(R_TOY, m, 0, 2), -0.99))
    check("B", "predict_user_user(Lea, H3) = 4 (only Lina is a neighbour)",
          lambda: eq(rs.predict_user_user(R_TOY, m, 0, 2), 4.0))
    check("B", "predict_user_user(Sara, H3) = 2 (only Clement is a neighbour)",
          lambda: eq(rs.predict_user_user(R_TOY, m, 3, 2), 2.0))
    check("B", "adjusted_sim_items(H3, H1) = 1.00 and (H3, H4) = -0.99",
          lambda: (close(rs.adjusted_sim_items(R_TOY, m, 2, 0), 1.0) and close(rs.adjusted_sim_items(R_TOY, m, 2, 3), -0.99),
                   "item similarities are wrong (center by the USER's mean)"))
    check("B", "adjusted_sim_items(H3, H2) = 0: only one common rater",
          lambda: (rs.adjusted_sim_items(R_TOY, m, 2, 1) == 0.0, "must be 0.0 when < min_common common raters"))
    check("B", "predict_item_item(Sara, H3) = 2 and (Lea, H3) = 5",
          lambda: (close(rs.predict_item_item(R_TOY, m, 3, 2), 2.0) and close(rs.predict_item_item(R_TOY, m, 0, 2), 5.0),
                   "wrong item-item prediction"))
    R_FB = np.array([[5, nan], [nan, 3]], dtype=float)  # users share no item: nobody can be a neighbour
    check("B", "fallback: no neighbour -> return the user's mean (5 here)",
          lambda: eq(rs.predict_user_user(R_FB, np.array([5.0, 3.0]), 0, 1), 5.0, 1e-2, "fallback"))
    P, E = pack()
    if P is None:
        return
    Rtr, _ = rs.train_test_split(P["R"], P["split_seed"])
    try:
        mt = rs.user_means(Rtr)
    except Exception:  # noqa: BLE001
        print("  (tests on your data skipped: user_means not working yet)")
        return
    p = E["probe"]
    check("B", "your data: user_means", lambda: eq(np.sum(rs.user_means(P["R"])), E["means_sum"], 1e-2))
    check("B", "your data: centered similarity of the probe pair of users",
          lambda: eq(rs.centered_sim_users(Rtr, mt, p["u"], p["v"]), E["sim_users"], 1e-2))
    check("B", "your data: user-user prediction for the probe (user, item)",
          lambda: eq(rs.predict_user_user(Rtr, mt, p["u"], p["j"]), E["pred_uu"], 1e-2))
    check("B", "your data: adjusted similarity of the probe pair of items",
          lambda: eq(rs.adjusted_sim_items(Rtr, mt, p["j"], p["k"]), E["sim_items"], 1e-2))
    check("B", "your data: item-item prediction for the probe (user, item)",
          lambda: eq(rs.predict_item_item(Rtr, mt, p["u"], p["j"]), E["pred_ii"], 1e-2))


def partC():
    print("\nPart C: evaluation")
    test = [(0, 0, 4.0), (1, 1, 2.0)]
    check("C", "rmse: errors 1 and 0 -> sqrt(0.5) = 0.707",
          lambda: eq(rs.rmse(test, lambda u, j: 3.0 if u == 0 else 2.0), 0.7071, 1e-3))
    test_p = [(0, 5, 5.0), (0, 6, 2.0), (1, 7, 4.0), (2, 8, 1.0)]
    # user 0: relevant {5}; user 1: relevant {7}; user 2: none -> skipped
    rec = lambda u, k: [5, 1] if u == 0 else [9, 10]  # noqa: E731
    check("C", "precision_at_k: users without a relevant item are skipped (expected 0.25 for k=2)",
          lambda: eq(rs.precision_at_k(test_p, rec, k=2), 0.25, 1e-3))
    check("C", "coverage: 3 distinct items in lists over 10 items = 0.3",
          lambda: eq(rs.coverage(lambda u, k: [0, 1] if u == 0 else [1, 2], 2, 10, k=2), 0.3, 1e-3))
    P, E = pack()
    if P is None:
        return
    Rtr, test = rs.train_test_split(P["R"], P["split_seed"])
    try:
        mt = rs.user_means(Rtr)
    except Exception:  # noqa: BLE001
        print("  (tests on your data skipped: user_means not working yet)")
        return
    check("C", "your data: RMSE of the user-mean baseline", lambda: eq(rs.rmse(test, lambda u, j: mt[u]), E["rmse_mean"], 1e-2))
    check("C", "your data: RMSE of user-user", lambda: eq(rs.rmse(test, lambda u, j: rs.predict_user_user(Rtr, mt, u, j)), E["rmse_uu"], 1e-2))
    check("C", "your data: RMSE of item-item", lambda: eq(rs.rmse(test, lambda u, j: rs.predict_item_item(Rtr, mt, u, j)), E["rmse_ii"], 1e-2))


_pack = {}


def pack():
    if "P" in _pack:
        return _pack["P"], _pack["E"]
    try:
        P = rs.load_pack(PACK)
        E = EXPECTED
    except Exception as e:  # noqa: BLE001
        print(f"  (tests on your data skipped: {e})")
        _pack["P"], _pack["E"] = None, None
        return None, None
    _pack["P"], _pack["E"] = P, E
    return P, E


if __name__ == "__main__":
    which = sys.argv[1].upper() if len(sys.argv) > 1 else "ABC"
    for part, fn in (("A", partA), ("B", partB), ("C", partC)):
        if part in which:
            fn()
    n_ok = sum(1 for _, _, ok in results if ok)
    print(f"\n{n_ok}/{len(results)} checks passed")
