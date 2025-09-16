import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit, train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
import mlflow
import mlflow.lightgbm
import joblib
import json
import os
import sys
from datetime import datetime, timedelta
from typing import Dict, Tuple, Optional, List
import optuna
import shap
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from features.feature_engineering import FeatureEngineer


class LightGBMForecaster:
    """
    LightGBM model for energy demand forecasting with MLflow tracking
    """
    
    def __init__(self, experiment_name: str = "energy_forecast_lgbm"):
        self.experiment_name = experiment_name
        self.model = None
        self.feature_engineer = FeatureEngineer()
        self.feature_columns = []
        self.best_params = None
        
        # Initialize MLflow
        mlflow.set_experiment(experiment_name)
        
    def prepare_data(self, df: pd.DataFrame, target_col: str = 'demand_mwh',
                    test_size: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Prepare data for training with temporal split
        """
        # Apply feature engineering
        df_features = self.feature_engineer.fit_transform(df, target_col)
        
        # Remove rows with NaN in target
        df_features = df_features.dropna(subset=[target_col])
        
        # Get feature columns (exclude non-features)
        exclude_cols = ['timestamp', 'location_id', target_col, 'event_type']
        feature_cols = [col for col in df_features.columns if col not in exclude_cols and df_features[col].dtype in ['float64', 'int64']]
        self.feature_columns = feature_cols
        
        # Temporal split (don't shuffle for time series!)
        split_index = int(len(df_features) * (1 - test_size))
        
        train_df = df_features.iloc[:split_index]
        test_df = df_features.iloc[split_index:]
        
        # Separate features and target
        X_train = train_df[self.feature_columns]
        y_train = train_df[target_col]
        X_test = test_df[self.feature_columns]
        y_test = test_df[target_col]
        
        # Handle missing values
        X_train = X_train.fillna(X_train.mean())
        X_test = X_test.fillna(X_train.mean())  # Use train mean for test
        
        return X_train, X_test, y_train, y_test
    
    def objective(self, trial, X_train, y_train, X_val, y_val):
        """
        Optuna objective function for hyperparameter tuning
        """
        params = {
            'objective': 'regression',
            'metric': 'mae',
            'boosting_type': 'gbdt',
            'num_leaves': trial.suggest_int('num_leaves', 20, 300),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'feature_fraction': trial.suggest_float('feature_fraction', 0.5, 1.0),
            'bagging_fraction': trial.suggest_float('bagging_fraction', 0.5, 1.0),
            'bagging_freq': trial.suggest_int('bagging_freq', 1, 7),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
            'max_depth': trial.suggest_int('max_depth', 3, 12),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
            'random_state': 42,
            'n_jobs': -1,
            'verbose': -1
        }
        
        # Train model
        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
        
        model = lgb.train(
            params,
            train_data,
            valid_sets=[val_data],
            num_boost_round=1000,
            callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
        )
        
        # Predict and evaluate
        y_pred = model.predict(X_val, num_iteration=model.best_iteration)
        mae = mean_absolute_error(y_val, y_pred)
        
        return mae
    
    def hyperparameter_search(self, X_train, y_train, n_trials: int = 50):
        """
        Perform hyperparameter optimization using Optuna
        """
        # Create validation split
        val_size = 0.2
        split_index = int(len(X_train) * (1 - val_size))
        
        X_tr = X_train.iloc[:split_index]
        y_tr = y_train.iloc[:split_index]
        X_val = X_train.iloc[split_index:]
        y_val = y_train.iloc[split_index:]
        
        # Create Optuna study
        study = optuna.create_study(direction='minimize', study_name='lgbm_optimization')
        study.optimize(
            lambda trial: self.objective(trial, X_tr, y_tr, X_val, y_val),
            n_trials=n_trials
        )
        
        self.best_params = study.best_params
        print(f"Best parameters: {self.best_params}")
        print(f"Best MAE: {study.best_value:.2f}")
        
        return self.best_params
    
    def train(self, X_train, y_train, X_test, y_test, 
             hyperparameter_search: bool = True, n_trials: int = 30):
        """
        Train LightGBM model with MLflow tracking
        """
        
        with mlflow.start_run(run_name=f"lgbm_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
            
            # Log data characteristics
            mlflow.log_param("train_samples", len(X_train))
            mlflow.log_param("test_samples", len(X_test))
            mlflow.log_param("n_features", len(self.feature_columns))
            mlflow.log_param("features", json.dumps(self.feature_columns[:20]))  # Log first 20 features
            
            # Hyperparameter search
            if hyperparameter_search:
                print("Starting hyperparameter search...")
                params = self.hyperparameter_search(X_train, y_train, n_trials)
            else:
                # Default parameters
                params = {
                    'objective': 'regression',
                    'metric': 'mae',
                    'boosting_type': 'gbdt',
                    'num_leaves': 31,
                    'learning_rate': 0.05,
                    'feature_fraction': 0.9,
                    'bagging_fraction': 0.8,
                    'bagging_freq': 5,
                    'verbose': -1,
                    'random_state': 42,
                    'n_jobs': -1
                }
            
            # Add fixed parameters
            params.update({
                'objective': 'regression',
                'metric': 'mae',
                'verbose': -1,
                'random_state': 42,
                'n_jobs': -1
            })
            
            # Log parameters
            mlflow.log_params(params)
            
            # Prepare datasets
            train_data = lgb.Dataset(X_train, label=y_train)
            val_data = lgb.Dataset(X_test, label=y_test, reference=train_data)
            
            # Train model
            print("Training LightGBM model...")
            self.model = lgb.train(
                params,
                train_data,
                valid_sets=[train_data, val_data],
                valid_names=['train', 'validation'],
                num_boost_round=1000,
                callbacks=[
                    lgb.early_stopping(50),
                    lgb.log_evaluation(100)
                ]
            )
            
            # Make predictions
            y_train_pred = self.model.predict(X_train, num_iteration=self.model.best_iteration)
            y_test_pred = self.model.predict(X_test, num_iteration=self.model.best_iteration)
            
            # Calculate metrics
            train_mae = mean_absolute_error(y_train, y_train_pred)
            train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
            train_mape = mean_absolute_percentage_error(y_train, y_train_pred) * 100
            
            test_mae = mean_absolute_error(y_test, y_test_pred)
            test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
            test_mape = mean_absolute_percentage_error(y_test, y_test_pred) * 100
            
            # Log metrics
            mlflow.log_metric("train_mae", train_mae)
            mlflow.log_metric("train_rmse", train_rmse)
            mlflow.log_metric("train_mape", train_mape)
            mlflow.log_metric("test_mae", test_mae)
            mlflow.log_metric("test_rmse", test_rmse)
            mlflow.log_metric("test_mape", test_mape)
            mlflow.log_metric("best_iteration", self.model.best_iteration)
            
            print(f"\nModel Performance:")
            print(f"Train MAE: {train_mae:.2f} MWh")
            print(f"Train RMSE: {train_rmse:.2f} MWh")
            print(f"Train MAPE: {train_mape:.2f}%")
            print(f"Test MAE: {test_mae:.2f} MWh")
            print(f"Test RMSE: {test_rmse:.2f} MWh")
            print(f"Test MAPE: {test_mape:.2f}%")
            
            # Feature importance
            importance = self.model.feature_importance(importance_type='gain')
            feature_importance = pd.DataFrame({
                'feature': self.feature_columns,
                'importance': importance
            }).sort_values('importance', ascending=False)
            
            print("\nTop 10 Most Important Features:")
            print(feature_importance.head(10))
            
            # Log feature importance
            mlflow.log_dict(
                feature_importance.head(20).to_dict(),
                "feature_importance.json"
            )
            
            # Create and log feature importance plot
            fig, ax = plt.subplots(figsize=(10, 6))
            feature_importance.head(20).plot(
                x='feature', y='importance', kind='barh', ax=ax
            )
            ax.set_title('Top 20 Feature Importance')
            ax.set_xlabel('Importance')
            plt.tight_layout()
            mlflow.log_figure(fig, "feature_importance.png")
            plt.close()
            
            # Log model
            mlflow.lightgbm.log_model(
                self.model,
                "model",
                registered_model_name="energy_forecast_lightgbm"
            )
            
            # Save artifacts
            self.save_model("models/lightgbm_model.pkl")
            
            return self.model, test_mae, test_mape
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions using trained model
        """
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        # Ensure same features
        X = X[self.feature_columns]
        
        # Handle missing values
        X = X.fillna(X.mean())
        
        return self.model.predict(X, num_iteration=self.model.best_iteration)
    
    def explain_predictions(self, X: pd.DataFrame, sample_size: int = 100):
        """
        Generate SHAP explanations for predictions
        """
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        # Sample data if too large
        if len(X) > sample_size:
            X_sample = X.sample(n=sample_size, random_state=42)
        else:
            X_sample = X
        
        # Create SHAP explainer
        explainer = shap.TreeExplainer(self.model)
        shap_values = explainer.shap_values(X_sample[self.feature_columns])
        
        # Create summary plot
        fig, ax = plt.subplots(figsize=(10, 6))
        shap.summary_plot(
            shap_values,
            X_sample[self.feature_columns],
            show=False
        )
        plt.title("SHAP Feature Importance")
        plt.tight_layout()
        
        return shap_values, fig
    
    def save_model(self, filepath: str):
        """
        Save model and related artifacts
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save model
        joblib.dump(self.model, filepath)
        
        # Save feature columns
        joblib.dump(self.feature_columns, filepath.replace('.pkl', '_features.pkl'))
        
        # Save feature engineer
        self.feature_engineer.save_scaler(filepath.replace('.pkl', '_scaler.pkl'))
        
        # Save best parameters
        if self.best_params:
            with open(filepath.replace('.pkl', '_params.json'), 'w') as f:
                json.dump(self.best_params, f)
        
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """
        Load model and related artifacts
        """
        self.model = joblib.load(filepath)
        self.feature_columns = joblib.load(filepath.replace('.pkl', '_features.pkl'))
        self.feature_engineer.load_scaler(filepath.replace('.pkl', '_scaler.pkl'))
        
        if os.path.exists(filepath.replace('.pkl', '_params.json')):
            with open(filepath.replace('.pkl', '_params.json'), 'r') as f:
                self.best_params = json.load(f)
        
        print(f"Model loaded from {filepath}")


def create_sample_data(n_days: int = 30) -> pd.DataFrame:
    """
    Create sample data for testing
    """
    np.random.seed(42)
    
    # Generate hourly timestamps
    dates = pd.date_range(
        start='2024-01-01',
        end=pd.Timestamp('2024-01-01') + timedelta(days=n_days),
        freq='h'
    )
    
    # Generate synthetic demand with patterns
    n_hours = len(dates)
    
    # Base demand
    base_demand = 1000
    
    # Daily pattern (higher during day)
    hour_of_day = np.array([d.hour for d in dates])
    daily_pattern = 200 * np.sin((hour_of_day - 6) * np.pi / 12)
    daily_pattern[hour_of_day < 6] = -100
    daily_pattern[hour_of_day > 22] = -100
    
    # Weekly pattern (lower on weekends)
    day_of_week = np.array([d.dayofweek for d in dates])
    weekly_pattern = np.where(day_of_week >= 5, -150, 0)
    
    # Random noise
    noise = np.random.normal(0, 50, n_hours)
    
    # Combine patterns
    demand = base_demand + daily_pattern + weekly_pattern + noise
    demand = np.maximum(demand, 100)  # Ensure positive
    
    # Create DataFrame
    df = pd.DataFrame({
        'timestamp': dates,
        'location_id': 'CAL',
        'demand_mwh': demand
    })
    
    # Add synthetic weather
    df['temp_c'] = 20 + 10 * np.sin(np.arange(n_hours) * 2 * np.pi / (24 * 7)) + np.random.normal(0, 2, n_hours)
    df['humidity'] = 50 + 20 * np.sin(np.arange(n_hours) * 2 * np.pi / (24)) + np.random.normal(0, 5, n_hours)
    df['wind_speed'] = np.abs(np.random.normal(5, 3, n_hours))
    
    return df


if __name__ == "__main__":
    print("Training LightGBM Energy Demand Forecaster")
    print("-" * 50)
    
    # Create sample data
    print("Generating sample data...")
    df = create_sample_data(n_days=60)
    print(f"Data shape: {df.shape}")
    print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    
    # Initialize model
    forecaster = LightGBMForecaster(experiment_name="energy_forecast_demo")
    
    # Prepare data
    print("\nPreparing features...")
    X_train, X_test, y_train, y_test = forecaster.prepare_data(df, test_size=0.2)
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Number of features: {len(forecaster.feature_columns)}")
    
    # Train model
    print("\nTraining model...")
    model, test_mae, test_mape = forecaster.train(
        X_train, y_train, X_test, y_test,
        hyperparameter_search=False  # Set to True for better performance
    )
    
    print("\n" + "="*50)
    print("Training complete!")
    print(f"Test MAE: {test_mae:.2f} MWh")
    print(f"Test MAPE: {test_mape:.2f}%")
    print("Model and artifacts saved to 'models/' directory")