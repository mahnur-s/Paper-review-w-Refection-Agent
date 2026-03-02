import pandas as pd
from collections import Counter
import json

FILE_PATH = "D:\Project\Dataset.xlsx"
SHEET_NAME = "Final_df"
OUTPUT_JSON = "top_keywords.json"

# Load Excel
df = pd.read_excel(FILE_PATH, sheet_name=SHEET_NAME)
df["Keywords"] = df["Keywords"].fillna("")

# Split keywords
all_keywords = []
for kw in df["Keywords"]:
    parts = [k.strip().lower() for k in str(kw).replace(";", ",").split(",") if k.strip()]
    all_keywords.extend(parts)

# Count frequencies
keyword_counts = Counter(all_keywords)

# Get top 20
top_20 = keyword_counts.most_common(20)

# Convert to JSON format
data = [{"term": k, "count": c} for k, c in top_20]

# Save
with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2)

print("Exported top keywords to top_keywords.json")