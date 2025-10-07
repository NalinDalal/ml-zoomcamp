import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

# Read the CSV file
def load_data(filename):
    """Load the automotive dataset from CSV file"""
    df = pd.read_csv(filename)
    
    # Clean column names (strip whitespace and convert to lowercase with underscores)
    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
    
    return df

# Question 1: Missing values
def count_missing_values(df):
    """Count missing values for specific columns"""
    print("=" * 60)
    print("QUESTION 1: Missing Values")
    print("=" * 60)
    
    columns_to_check = ['engine_displacement', 'engine_hp', 'engine_cylinders', 'year']
    
    # Map column names that might be different
    column_mapping = {
        'horsepower': 'engine_hp',
        'vehicle_weight': 'vehicle_weight',
        'model_year': 'year'
    }
    
    for col in columns_to_check:
        if col in df.columns:
            missing = df[col].isna().sum()
            print(f"{col}: {missing} missing values")
    
    # Check if there's a column that matches the pattern
    print("\nAvailable columns:")
    print(df.columns.tolist())
    print()

# Question 2: Median for horsepower
def calculate_hp_median(df):
    """Calculate median horsepower"""
    print("=" * 60)
    print("QUESTION 2: Median for Horsepower")
    print("=" * 60)
    
    hp_column = 'engine_hp'
    if hp_column in df.columns:
        median_hp = df[hp_column].median()
        print(f"Median horsepower: {median_hp}")
        
        # Determine which range it falls into
        ranges = [(0, 49), (50, 99), (100, 149), (150, 199), (200, float('inf'))]
        range_labels = ['49', '99', '149', '199', '200+']
        
        for i, (low, high) in enumerate(ranges):
            if low <= median_hp <= high:
                print(f"Falls into range: {range_labels[i]}")
                break
    print()

# Question 3: Filling NAs - Compare mean vs 0
def compare_filling_strategies(df):
    """Compare filling NAs with 0 vs mean"""
    print("=" * 60)
    print("QUESTION 3: Filling NAs (0 vs Mean)")
    print("=" * 60)
    
    hp_column = 'engine_hp'
    target_column = 'msrp'
    
    if hp_column not in df.columns or target_column not in df.columns:
        print("Required columns not found")
        return
    
    # Select features for model
    feature_cols = ['year', 'engine_hp', 'engine_cylinders']
    feature_cols = [col for col in feature_cols if col in df.columns]
    
    # Prepare data
    df_work = df[feature_cols + [target_column]].copy()
    
    # Strategy 1: Fill with 0
    df_fill_0 = df_work.copy()
    df_fill_0[hp_column] = df_fill_0[hp_column].fillna(0)
    df_fill_0 = df_fill_0.dropna()
    
    # Strategy 2: Fill with mean
    df_fill_mean = df_work.copy()
    mean_hp = df_fill_mean[hp_column].mean()
    df_fill_mean[hp_column] = df_fill_mean[hp_column].fillna(mean_hp)
    df_fill_mean = df_fill_mean.dropna()
    
    # Train simple models and compare
    if len(df_fill_0) > 0 and len(df_fill_mean) > 0:
        X_0 = df_fill_0[feature_cols]
        y_0 = df_fill_0[target_column]
        
        X_mean = df_fill_mean[feature_cols]
        y_mean = df_fill_mean[target_column]
        
        # Simple train-test split
        from sklearn.linear_model import LinearRegression
        
        model_0 = LinearRegression()
        model_mean = LinearRegression()
        
        X_train_0, X_test_0, y_train_0, y_test_0 = train_test_split(X_0, y_0, test_size=0.2, random_state=42)
        X_train_mean, X_test_mean, y_train_mean, y_test_mean = train_test_split(X_mean, y_mean, test_size=0.2, random_state=42)
        
        model_0.fit(X_train_0, y_train_0)
        model_mean.fit(X_train_mean, y_train_mean)
        
        rmse_0 = np.sqrt(mean_squared_error(y_test_0, model_0.predict(X_test_0)))
        rmse_mean = np.sqrt(mean_squared_error(y_test_mean, model_mean.predict(X_test_mean)))
        
        print(f"RMSE with filling 0: {rmse_0:.2f}")
        print(f"RMSE with filling mean: {rmse_mean:.2f}")
        print(f"Difference: {abs(rmse_0 - rmse_mean):.2f}")
        
        if abs(rmse_0 - rmse_mean) < 100:
            print("Both strategies are approximately equal")
        elif rmse_mean < rmse_0:
            print("Filling with mean performs better")
        else:
            print("Filling with 0 performs better")
    print()

# Question 4: Best regularization parameter
def find_best_regularization(df):
    """Test different Ridge regularization parameters"""
    print("=" * 60)
    print("QUESTION 4: Best Regularization Parameter")
    print("=" * 60)
    
    target_column = 'msrp'
    
    # Prepare features
    feature_cols = ['year', 'engine_hp', 'engine_cylinders']
    feature_cols = [col for col in feature_cols if col in df.columns]
    
    # Clean data
    df_work = df[feature_cols + [target_column]].copy()
    df_work = df_work.dropna()
    
    if len(df_work) == 0:
        print("No data available after cleaning")
        return
    
    X = df_work[feature_cols]
    y = df_work[target_column]
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Test different alpha values
    alphas = [0, 0.01, 1, 10, 100]
    
    print("Testing regularization parameters:")
    best_alpha = None
    best_rmse = float('inf')
    
    for alpha in alphas:
        model = Ridge(alpha=alpha, random_state=42)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        
        print(f"Alpha = {alpha:6.2f}: RMSE = {rmse:.2f}")
        
        if rmse < best_rmse:
            best_rmse = rmse
            best_alpha = alpha
    
    print(f"\nBest regularization parameter: {best_alpha}")
    print()

# Question 5: RMSE Standard Deviation (Cross-validation)
def calculate_rmse_std(df, n_splits=5):
    """Calculate RMSE standard deviation across multiple splits"""
    print("=" * 60)
    print("QUESTION 5: RMSE Standard Deviation")
    print("=" * 60)
    
    target_column = 'msrp'
    
    # Prepare features
    feature_cols = ['year', 'engine_hp', 'engine_cylinders']
    feature_cols = [col for col in feature_cols if col in df.columns]
    
    # Clean data
    df_work = df[feature_cols + [target_column]].copy()
    df_work = df_work.dropna()
    
    if len(df_work) == 0:
        print("No data available after cleaning")
        return
    
    X = df_work[feature_cols]
    y = df_work[target_column]
    
    # Perform multiple train-test splits
    rmse_scores = []
    
    for seed in range(n_splits):
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)
        
        model = Ridge(alpha=0, random_state=42)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        rmse_scores.append(rmse)
    
    std_rmse = np.std(rmse_scores)
    mean_rmse = np.mean(rmse_scores)
    
    print(f"RMSE scores across {n_splits} splits:")
    for i, score in enumerate(rmse_scores):
        print(f"  Split {i+1}: {score:.2f}")
    
    print(f"\nMean RMSE: {mean_rmse:.2f}")
    print(f"Standard deviation: {std_rmse:.3f}")
    
    # Determine which range it falls into
    ranges = [(0, 0.001), (0.001, 0.006), (0.006, 0.060), (0.060, 0.600), (0.600, float('inf'))]
    range_labels = ['0.001', '0.006', '0.060', '0.600', '0.600+']
    
    for i, (low, high) in enumerate(ranges):
        if low <= std_rmse < high:
            print(f"Falls closest to: {range_labels[i]}")
            break
    print()

# Question 6: Evaluation on test set
def evaluate_on_test(df):
    """Train on full training set and evaluate on test set"""
    print("=" * 60)
    print("QUESTION 6: Evaluation on Test Set")
    print("=" * 60)
    
    target_column = 'msrp'
    
    # Prepare features
    feature_cols = ['year', 'engine_hp', 'engine_cylinders']
    feature_cols = [col for col in feature_cols if col in df.columns]
    
    # Clean data
    df_work = df[feature_cols + [target_column]].copy()
    df_work = df_work.dropna()
    
    if len(df_work) == 0:
        print("No data available after cleaning")
        return
    
    X = df_work[feature_cols]
    y = df_work[target_column]
    
    # Split into train and test (80-20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train Ridge model with best alpha from Q4
    model = Ridge(alpha=0, random_state=42)
    model.fit(X_train, y_train)
    
    # Predict on test set
    y_pred = model.predict(X_test)
    
    # Calculate RMSE
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    print(f"Test set size: {len(X_test)}")
    print(f"RMSE on test set: {rmse:.2f}")
    
    # Determine which range it falls into
    ranges = [(0, 0.15), (0.15, 0.515), (0.515, 5.15), (5.15, 51.5), (51.5, float('inf'))]
    range_labels = ['0.15', '0.515', '5.15', '51.5', '51.5+']
    
    for i, (low, high) in enumerate(ranges):
        if low <= rmse < high:
            print(f"Falls closest to: {range_labels[i]}")
            break
    print()

# Main execution
def main():
    """Main function to run all analyses"""
    filename = input("Enter the CSV filename (or press Enter for 'car_data.csv'): ").strip()
    if not filename:
        filename = 'data.csv'
    
    try:
        df = load_data(filename)
        print(f"\nLoaded {len(df)} records from {filename}")
        print(f"Columns: {df.columns.tolist()}\n")
        
        # Run all analyses
        count_missing_values(df)
        calculate_hp_median(df)
        compare_filling_strategies(df)
        find_best_regularization(df)
        calculate_rmse_std(df)
        evaluate_on_test(df)
        
    except FileNotFoundError:
        print(f"Error: File '{filename}' not found.")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
