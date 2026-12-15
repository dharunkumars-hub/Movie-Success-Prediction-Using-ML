import pandas as pd
df = pd.read_csv(r'd:\cl\cineai\data\indian_movies_dataset_big.csv')
print("Unique results:", df['result'].unique().tolist())
print("Value counts:\n", df['result'].value_counts())
