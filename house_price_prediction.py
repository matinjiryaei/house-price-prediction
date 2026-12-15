import pandas as pd
from sklearn.datasets import fetch_california_housing
import matplotlib.pyplot as plt
import seaborn as sns

housing = fetch_california_housing(as_frame=True)

df = housing.frame

correlation = df.corr(numeric_only=True)

print(
    correlation["MedHouseVal"]
    .sort_values(ascending=False)
    .round(3)
)

plt.figure(figsize=(10, 8))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    center=0
)

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()
