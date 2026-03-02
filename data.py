import pandas as pd
from collections import Counter 

PATH = "D:\Project\Dataset.xlsx"
df = pd.read_excel(PATH)
df["Keywords"] = df["Keywords"].fillna("")

all_keywords = []
for kw in df["Keywords"]:
    parts = [k.strip().lower() for k in str(kw).replace(";", ",").split(",") if k.strip()]
    all_keywords.extend(parts)

# Count frequencies
keyword_counts = Counter(all_keywords)

# Show top 20 most frequent keywords
top_n = 20
print(f"\nTop {top_n} most frequent keywords:\n")
for keyword, count in keyword_counts.most_common(top_n):
    print(f"{keyword}: {count}")

