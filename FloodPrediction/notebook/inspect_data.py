import pandas as pd
df = pd.read_excel("../dataset/data/flood dataset.xlsx")
print("Columns:")
print(df.columns.tolist())
print("\nShape:", df.shape)
print("\nFirst 3 rows:")
print(df.head(3))
