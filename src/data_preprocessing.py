import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os

class DataPreprocessor:
    """Handle data loading, cleaning, and preprocessing"""
    
    def __init__(self, data_path):
        self.data_path = data_path
        self.scaler = StandardScaler()
        self.df = None
        
    def load_data(self):
        """Load raw data from CSV"""
        self.df = pd.read_csv(self.data_path)
        print(f"Data loaded: {self.df.shape[0]} rows, {self.df.shape[1]} columns")
        return self.df
    
    def handle_missing_values(self):
        """Handle missing values"""
        # Check for missing values
        missing = self.df.isnull().sum()
        if missing.any():
            print(f"Missing values found:\n{missing[missing > 0]}")
            
            # Fill numeric columns with median
            numeric_cols = self.df.select_dtypes(include=[np.number]).columns
            self.df[numeric_cols] = self.df[numeric_cols].fillna(self.df[numeric_cols].median())
            
            # Fill categorical columns with mode
            categorical_cols = self.df.select_dtypes(include=['object']).columns
            for col in categorical_cols:
                if not self.df[col].empty:
                    self.df[col].fillna(self.df[col].mode()[0], inplace=True)
        else:
            print("No missing values found")
        
        return self.df
    
    def remove_outliers(self, columns=None, threshold=3):
        """Remove outliers using Z-score method"""
        df_clean = self.df.copy()
        
        if columns is None:
            # Use numeric columns except ID and target
            columns = df_clean.select_dtypes(include=[np.number]).columns.tolist()
            columns = [col for col in columns if col not in ['id', 'Price']]
        
        initial_shape = df_clean.shape[0]
        
        for col in columns:
            if col in df_clean.columns and df_clean[col].dtype in [np.float64, np.int64]:
                z_scores = np.abs((df_clean[col] - df_clean[col].mean()) / df_clean[col].std())
                df_clean = df_clean[z_scores < threshold]
        
        print(f"Outliers removed: {initial_shape - df_clean.shape[0]} rows. New shape: {df_clean.shape}")
        self.df = df_clean
        return self.df
    
    def encode_categorical(self, categorical_columns=None):
        """Encode categorical variables"""
        if categorical_columns is None:
            categorical_columns = self.df.select_dtypes(include=['object', 'category']).columns.tolist()
            # Exclude ID and Date columns
            categorical_columns = [col for col in categorical_columns if col not in ['id', 'Date']]
        
        if categorical_columns:
            print(f"Encoding categorical columns: {categorical_columns}")
            self.df = pd.get_dummies(self.df, columns=categorical_columns, drop_first=True)
        
        return self.df
    
    def drop_unnecessary_columns(self):
        """Drop columns not needed for modeling"""
        cols_to_drop = ['id', 'Date']
        existing_cols_to_drop = [col for col in cols_to_drop if col in self.df.columns]
        
        if existing_cols_to_drop:
            print(f"Dropping columns: {existing_cols_to_drop}")
            self.df = self.df.drop(columns=existing_cols_to_drop)
        
        return self.df
    
    def save_processed_data(self, output_path):
        """Save processed data"""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        self.df.to_csv(output_path, index=False)
        print(f"Processed data saved to {output_path}")
        
    def split_data(self, target_column='Price', test_size=0.2, random_state=42):
        """Split data into train and test sets"""
        X = self.df.drop(columns=[target_column])
        y = self.df[target_column]
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        print(f"Data split: Train={X_train.shape}, Test={X_test.shape}")
        
        return X_train, X_test, y_train, y_test
    
    def scale_features(self, X_train, X_test):
        """Scale numerical features"""
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Convert back to DataFrame
        X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
        X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)
        
        return X_train_scaled, X_test_scaled
