from pathlib import Path
import json
from collections import Counter
from itertools import combinations
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "transactions.csv"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)
transactions = [set(g["product_name"].tolist()) for _, g in df.groupby("transaction_id")]
n_trans = len(transactions)
item_counts = Counter()
pair_counts = Counter()
triple_counts = Counter()

for basket in transactions:
    for item in basket:
        item_counts[(item,)] += 1
    for pair in combinations(sorted(basket), 2):
        pair_counts[pair] += 1
    for tri in combinations(sorted(basket), 3):
        triple_counts[tri] += 1

min_support = 0.02
itemset_rows = []
for counter in (item_counts, pair_counts, triple_counts):
    for itemset, count in counter.items():
        support = count / n_trans
        if support >= min_support:
            itemset_rows.append({"support": support, "itemsets": frozenset(itemset)})
frequent_itemsets = pd.DataFrame(itemset_rows).sort_values("support", ascending=False).reset_index(drop=True)

rules_rows = []
for (a, b), count_ab in pair_counts.items():
    support_ab = count_ab / n_trans
    if support_ab < min_support:
        continue
    count_a = item_counts[(a,)]
    count_b = item_counts[(b,)]
    conf = count_ab / count_a
    lift = conf / (count_b / n_trans)
    if conf >= 0.30 and lift >= 1.05:
        rules_rows.append({"antecedents": frozenset([a]), "consequents": frozenset([b]), "support": support_ab, "confidence": conf, "lift": lift, "antecedents_str": a, "consequents_str": b, "rule_label": f"{a} → {b}"})
    conf2 = count_ab / count_b
    lift2 = conf2 / (count_a / n_trans)
    if conf2 >= 0.30 and lift2 >= 1.05:
        rules_rows.append({"antecedents": frozenset([b]), "consequents": frozenset([a]), "support": support_ab, "confidence": conf2, "lift": lift2, "antecedents_str": b, "consequents_str": a, "rule_label": f"{b} → {a}"})

rules = pd.DataFrame(rules_rows).sort_values(["lift", "confidence", "support"], ascending=False).reset_index(drop=True)
joblib.dump(rules, MODELS_DIR / "association_rules.pkl")
joblib.dump(frequent_itemsets, MODELS_DIR / "frequent_itemsets.pkl")

summary = {
    "so_giao_dich": int(df["transaction_id"].nunique()),
    "so_dong_du_lieu": int(len(df)),
    "so_san_pham_khac_nhau": int(df["product_name"].nunique()),
    "san_pham_noi_bat": str(df["product_name"].value_counts().idxmax()),
    "so_luat_ket_hop": int(len(rules)),
    "avg_support": round(float(rules["support"].mean()), 4) if not rules.empty else 0.0,
    "avg_confidence": round(float(rules["confidence"].mean()), 4) if not rules.empty else 0.0,
    "avg_lift": round(float(rules["lift"].mean()), 4) if not rules.empty else 0.0,
}
with open(MODELS_DIR / "summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print("Đã tạo model artifacts thành công.")
