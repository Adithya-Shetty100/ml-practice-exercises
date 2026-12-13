import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

CSV = "91a5c4a5-2960-49ef-a3f8-8c5965c1e314-carprices-truncated.csv"

df = pd.read_csv(CSV)
print("shape:", df.shape)
print(df.describe().round(3), "\n")

X = StandardScaler().fit_transform(df)

rows = []
for k in [2, 3, 4, 5, 6]:
    km = KMeans(n_clusters=k, init="random", random_state=9001, n_init=20)
    labels = km.fit_predict(X)
    counts = np.bincount(labels, minlength=k)
    rows.append(
        {
            "K": k,
            "inertia": km.inertia_,
            "silhouette": silhouette_score(X, labels),
            "counts": sorted(counts.tolist(), reverse=True),
            "counts_by_label": counts.tolist(),
        }
    )

res = pd.DataFrame(rows)
res["drop_from_prev"] = -res["inertia"].diff()

pd.set_option("display.width", 200)
print(res.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

best_drop = res.loc[res["drop_from_prev"].idxmax()]
print(f"\nLargest inertia drop: K={int(best_drop.K - 1)} -> K={int(best_drop.K)} "
      f"(drop = {best_drop.drop_from_prev:.4f})  => elbow optimal K = {int(best_drop.K)}")
print(f"Best silhouette: K = {int(res.loc[res['silhouette'].idxmax(), 'K'])} "
      f"({res['silhouette'].max():.4f})")
