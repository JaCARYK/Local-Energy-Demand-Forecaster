import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Tuple
from datetime import datetime, timedelta
import holidays
from sklearn.preprocessing import StandardScaler, RobustScaler
import joblib
import warnings
warnings.filterwarnings('ignore')


class FeatureEngineer:
    """
    Feature engineering for energy demand forecasting
    Creates time-based, lag, rolling, and external features
    """
    
    def __init__(self, location: str = 'US', scaler_type: str = 'robust'):
        self.location = location
        self.holidays = holidays.US()  # Can be customized per country
        self.scaler_type = scaler_type
        self.scaler = None
        self.feature_columns = []
        
    def create_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create time-based features from timestamp
        """
        df = df.copy()
        
        # Basic time features
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['day_of_month'] = df['timestamp'].dt.day
        df['day_of_year'] = df['timestamp'].dt.dayofyear
        df['week_of_year'] = df['timestamp'].dt.isocalendar().week
        df['month'] = df['timestamp'].dt.month
        df['quarter'] = df['timestamp'].dt.quarter
        df['year'] = df['timestamp'].dt.year
        
        # Binary features
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['is_holiday'] = df['timestamp'].dt.date.apply(lambda x: x in self.holidays).astype(int)
        
        # Cyclical encoding for periodic features
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        
        df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        # Business hours indicator
        df['is_business_hour'] = ((df['hour'] >= 9) & (df['hour'] <= 17) & (df['is_weekend'] == 0)).astype(int)
        
        # Peak hours (typically 4-9 PM)
        df['is_peak_hour'] = ((df['hour'] >= 16) & (df['hour'] <= 21)).astype(int)
        
        return df
    
    def create_lag_features(self, df: pd.DataFrame, target_col: str = 'demand_mwh', 
                          lags: List[int] = None) -> pd.DataFrame:
        """
        Create lag features for the target variable
        """
        df = df.copy()
        
        if lags is None:
            # Default lags: 1h, 2h, 3h, 24h (yesterday same hour), 48h, 72h, 168h (week ago)
            lags = [1, 2, 3, 24, 48, 72, 168]
        
        for lag in lags:
            df[f'{target_col}_lag_{lag}h'] = df.groupby('location_id')[target_col].shift(lag)
        
        # Difference features (momentum)
        df[f'{target_col}_diff_1h'] = df.groupby('location_id')[target_col].diff(1)
        df[f'{target_col}_diff_24h'] = df.groupby('location_id')[target_col].diff(24)
        
        return df
    
    def create_rolling_features(self, df: pd.DataFrame, target_col: str = 'demand_mwh',
                              windows: List[int] = None) -> pd.DataFrame:
        """
        Create rolling window statistics
        """
        df = df.copy()
        
        if windows is None:
            windows = [3, 6, 12, 24, 48]  # Hours
        
        for window in windows:
            # Rolling mean
            df[f'{target_col}_rolling_mean_{window}h'] = (
                df.groupby('location_id')[target_col]
                .transform(lambda x: x.rolling(window, min_periods=1).mean())
            )
            
            # Rolling std
            df[f'{target_col}_rolling_std_{window}h'] = (
                df.groupby('location_id')[target_col]
                .transform(lambda x: x.rolling(window, min_periods=2).std())
            )
            
            # Rolling min/max
            df[f'{target_col}_rolling_min_{window}h'] = (
                df.groupby('location_id')[target_col]
                .transform(lambda x: x.rolling(window, min_periods=1).min())
            )
            
            df[f'{target_col}_rolling_max_{window}h'] = (
                df.groupby('location_id')[target_col]
                .transform(lambda x: x.rolling(window, min_periods=1).max())
            )
        
        # Exponentially weighted moving average
        df[f'{target_col}_ewm_12h'] = (
            df.groupby('location_id')[target_col]
            .transform(lambda x: x.ewm(span=12, adjust=False).mean())
        )
        
        return df
    
    def create_weather_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create weather-related features
        """
        df = df.copy()
        
        # Temperature features
        if 'temp_c' in df.columns:
            # Temperature squared (non-linear relationship)
            df['temp_c_squared'] = df['temp_c'] ** 2
            
            # Temperature deviation from comfortable (20°C)
            df['temp_deviation'] = np.abs(df['temp_c'] - 20)
            
            # Lag temperature features
            df['temp_lag_1h'] = df.groupby('location_id')['temp_c'].shift(1)
            df['temp_lag_24h'] = df.groupby('location_id')['temp_c'].shift(24)
            
            # Temperature change rate
            df['temp_change_1h'] = df.groupby('location_id')['temp_c'].diff(1)
            df['temp_change_24h'] = df.groupby('location_id')['temp_c'].diff(24)
            
            # Rolling temperature stats
            df['temp_rolling_mean_24h'] = (
                df.groupby('location_id')['temp_c']
                .transform(lambda x: x.rolling(24, min_periods=1).mean())
            )
        
        # Humidity features
        if 'humidity' in df.columns:
            df['humidity_high'] = (df['humidity'] > 70).astype(int)
            df['humidity_low'] = (df['humidity'] < 30).astype(int)
        
        # Wind features
        if 'wind_speed' in df.columns:
            df['wind_speed_squared'] = df['wind_speed'] ** 2
            df['high_wind'] = (df['wind_speed'] > 10).astype(int)
        
        # Comfort index (combination of temp and humidity)
        if 'temp_c' in df.columns and 'humidity' in df.columns:
            # Simplified heat index
            df['heat_index'] = df['temp_c'] + 0.5 * (df['humidity'] - 50)
            
            # Comfort zone indicator
            df['comfortable'] = (
                (df['temp_c'] >= 18) & (df['temp_c'] <= 24) & 
                (df['humidity'] >= 30) & (df['humidity'] <= 60)
            ).astype(int)
        
        return df
    
    def create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create interaction features between different feature groups
        """
        df = df.copy()
        
        # Time-temperature interactions
        if 'temp_c' in df.columns:
            df['hour_temp_interaction'] = df['hour'] * df['temp_c']
            df['weekend_temp_interaction'] = df['is_weekend'] * df['temp_c']
            df['peak_hour_temp'] = df['is_peak_hour'] * df['temp_c']
        
        # Time-demand interactions
        if 'demand_mwh_lag_24h' in df.columns:
            df['weekend_demand_lag'] = df['is_weekend'] * df['demand_mwh_lag_24h']
            df['peak_hour_demand_lag'] = df['is_peak_hour'] * df['demand_mwh_lag_24h']
        
        return df
    
    def create_event_features(self, df: pd.DataFrame, events_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Create features based on special events
        """
        df = df.copy()
        
        # Initialize event features
        df['event_active'] = 0
        df['event_type'] = 'none'
        df['expected_attendance'] = 0
        
        if events_df is not None and not events_df.empty:
            # Merge events with main dataframe
            for _, event in events_df.iterrows():
                mask = (
                    (df['timestamp'] >= event['start_time']) & 
                    (df['timestamp'] <= event['end_time']) &
                    (df['location_id'] == event['location_id'])
                )
                
                df.loc[mask, 'event_active'] = 1
                df.loc[mask, 'event_type'] = event['event_type']
                df.loc[mask, 'expected_attendance'] = event.get('expected_attendance', 0)
        
        # Create dummy variables for event types
        if df['event_type'].nunique() > 1:
            event_dummies = pd.get_dummies(df['event_type'], prefix='event_type')
            df = pd.concat([df, event_dummies], axis=1)
        
        return df
    
    def fit_transform(self, df: pd.DataFrame, target_col: str = 'demand_mwh',
                     weather_df: Optional[pd.DataFrame] = None,
                     events_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Apply all feature engineering steps
        """
        # Ensure timestamp is datetime
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Sort by timestamp
        df = df.sort_values(['location_id', 'timestamp']).reset_index(drop=True)
        
        # Create features
        print("Creating time features...")
        df = self.create_time_features(df)
        
        print("Creating lag features...")
        df = self.create_lag_features(df, target_col)
        
        print("Creating rolling features...")
        df = self.create_rolling_features(df, target_col)
        
        # Merge weather data if provided
        if weather_df is not None:
            print("Merging weather data...")
            weather_df['timestamp'] = pd.to_datetime(weather_df['timestamp'])
            df = pd.merge(df, weather_df, on=['timestamp', 'location_id'], how='left')
            
            print("Creating weather features...")
            df = self.create_weather_features(df)
        
        # Add event features
        print("Creating event features...")
        df = self.create_event_features(df, events_df)
        
        # Create interaction features
        print("Creating interaction features...")
        df = self.create_interaction_features(df)
        
        # Select numeric features for scaling
        numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
        exclude_cols = ['timestamp', target_col, 'location_id']
        self.feature_columns = [col for col in numeric_features if col not in exclude_cols]
        
        # Fit scaler
        if self.scaler is None:
            print(f"Fitting {self.scaler_type} scaler...")
            if self.scaler_type == 'standard':
                self.scaler = StandardScaler()
            else:
                self.scaler = RobustScaler()
            
            # Fit only on non-null values
            df_clean = df[self.feature_columns].dropna()
            if not df_clean.empty:
                self.scaler.fit(df_clean)
        
        return df
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform features using fitted scaler
        """
        if self.scaler is not None and self.feature_columns:
            # Apply scaling
            df_scaled = df.copy()
            df_scaled[self.feature_columns] = self.scaler.transform(df[self.feature_columns])
            return df_scaled
        return df
    
    def save_scaler(self, filepath: str):
        """Save fitted scaler"""
        if self.scaler is not None:
            joblib.dump(self.scaler, filepath)
            joblib.dump(self.feature_columns, filepath.replace('.pkl', '_columns.pkl'))
            print(f"Scaler saved to {filepath}")
    
    def load_scaler(self, filepath: str):
        """Load fitted scaler"""
        self.scaler = joblib.load(filepath)
        self.feature_columns = joblib.load(filepath.replace('.pkl', '_columns.pkl'))
        print(f"Scaler loaded from {filepath}")
    
    def get_feature_importance_candidates(self) -> List[str]:
        """
        Get list of features that are good candidates for feature importance analysis
        """
        important_patterns = [
            'lag_', 'rolling_mean_', 'temp', 'humidity', 'hour', 'day_of_week',
            'is_weekend', 'is_holiday', 'is_peak_hour', 'cdd', 'hdd'
        ]
        
        candidates = []
        for col in self.feature_columns:
            for pattern in important_patterns:
                if pattern in col.lower():
                    candidates.append(col)
                    break
        
        return candidates


if __name__ == "__main__":
    # Example usage
    print("Feature Engineering Example")
    
    # Create sample data
    dates = pd.date_range(start='2024-01-01', end='2024-01-07', freq='h')
    sample_data = pd.DataFrame({
        'timestamp': dates,
        'location_id': 'CAL',
        'demand_mwh': np.random.normal(1000, 100, len(dates))
    })
    
    # Create feature engineer
    fe = FeatureEngineer()
    
    # Apply feature engineering
    features_df = fe.fit_transform(sample_data)
    
    print(f"\nOriginal shape: {sample_data.shape}")
    print(f"After feature engineering: {features_df.shape}")
    print(f"\nNew features created: {len(fe.feature_columns)}")
    print(f"Sample features: {fe.feature_columns[:10]}")
    
    # Show sample of engineered features
    print("\nSample of engineered data:")
    print(features_df[['timestamp', 'demand_mwh', 'hour', 'day_of_week', 
                       'is_weekend', 'demand_mwh_lag_24h']].head(30))