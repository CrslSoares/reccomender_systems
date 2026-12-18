# Practical Work: Recommender Systems

## 1. Objectives

- Implement content-based filtering and user-user / item-item collaborative filtering.
- Evaluate a rating predictor with the RMSE.
- Justify the design choices of the implementation.

## 2. Material

```
.
├── recsys.py          # functions to complete (TODO)
├── experiments.py     # evaluation script (TODO)
├── check.py           # unit tests: python check.py [A|B|C]
├── requirements.txt
└── data/              # dataset (the same for everyone)
    ├── hotels.csv
    └── ratings.csv
```

Setup:

```bash
python3 -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 3. Part A: Content-based filtering

Complete these functions in `recsys.py`: `min_max_scale`, `cosine`, `build_user_profile`, `recommend_content`.

Run `python check.py A`.

Why do we normalize numerical features before computing cosine similarity?

## 4. Part B: Collaborative filtering

Complete these functions: `user_means`, `centered_sim_users`, `predict_user_user`, `adjusted_sim_items`, `predict_item_item`.

Run `python check.py B`.

Why do we center ratings when computing similarities? What happens when no eligible neighbor is found?

## 5. Part C: Evaluation

Complete `rmse` and `precision_at_k` in `recsys.py`.

Complete the two loops marked TODO in `experiments.py`, then run `python experiments.py`.

Run `python check.py C`, then `python experiments.py`.