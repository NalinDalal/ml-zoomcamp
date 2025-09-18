import pandas as pd

df = pd.read_csv("car_fuel_efficiency.csv")

# Clean headers from stray escape codes/spaces
df.columns = df.columns.str.strip().str.replace(r'\x1b\[[0-9;]*m', '', regex=True)

# Q2: Records count
print("Records count:", df.shape[0])

# Q3: Fuel types
print("Fuel types:", df['fuel_type'].nunique())

# Q4: Missing values
print("Missing values:", df.isnull().sum().sum())

# Q5: Max fuel efficiency
print("Max fuel efficiency:", df['fuel_efficiency_mpg'].max())

# Q6: Median value of horsepower trend
median_by_year = df.groupby('model_year')['horsepower'].median()
if median_by_year.iloc[-1] > median_by_year.iloc[0]:
    print("Median horsepower: Yes, it increased")
elif median_by_year.iloc[-1] < median_by_year.iloc[0]:
    print("Median[48;54;204;1728;2856t horsepower: Yes, it decreased")
else:
    print("Median horsepower: No")

# Q7: Sum of weights
print("Sum of weights:", df['vehicle_weight'].sum())

