import pandas as pd
df = pd.read_csv(r'd:\cl\cineai\data\indian_movies_dataset_big.csv')
print("Columns:", df.columns.tolist())
if 'Success_Class' in df.columns:
    print("Success_Class unique values:", df['Success_Class'].unique().tolist())
else:
    print("Success_Class column NOT FOUND!")
    # Check other columns
    print("First row Sample:", df.iloc[0].to_dict())
