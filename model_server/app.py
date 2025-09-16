from fastapi import FastAPI, HTTPException, BackgroundTasks, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict, Any
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import joblib
import os
import sys
import json
import logging
from prometheus_client import Counter, Histogram, Gauge, generate_latest
from prometheus_client.core import CollectorRegistry
import time
import shap
import base64
from io import BytesIO
import matplotlib.pyplot as plt
import asyncio
from contextlib import asynccontextmanager

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from features.feature_engineering import FeatureEngineer
from ingestion.weather_connector import WeatherConnector, LocationMapper

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Prometheus metrics
registry = CollectorRegistry()
prediction_counter = Counter('model_predictions_total', 'Total number of predictions', registry=registry)
prediction_latency = Histogram('model_prediction_duration_seconds', 'Prediction latency', registry=registry)
model_load_time = Gauge('model_load_duration_seconds', 'Model loading time', registry=registry)
active_model_version = Gauge('active_model_version', 'Currently active model version', registry=registry)


# Pydantic models
class PredictionRequest(BaseModel):
    timestamp: datetime
    location_id: str = Field(default="CAL", description="Location identifier (e.g., CAL for California)")
    horizon_hours: int = Field(default=24, ge=1, le=168, description="Forecast horizon in hours")
    include_weather: bool = Field(default=True, description="Include weather data in prediction")
    include_explainability: bool = Field(default=False, description="Include SHAP explanations")
    
    @validator('timestamp')
    def validate_timestamp(cls, v):
        if v > datetime.now() + timedelta(days=7):
            raise ValueError("Timestamp too far in the future (max 7 days)")
        return v

class BatchPredictionRequest(BaseModel):
    requests: List[PredictionRequest]
    
    @validator('requests')
    def validate_batch_size(cls, v):
        if len(v) > 100:
            raise ValueError("Batch size too large (max 100)")
        return v

class PredictionResponse(BaseModel):
    timestamp: datetime
    location_id: str
    predictions: List[Dict[str, Any]]
    metadata: Dict[str, Any]
    explainability: Optional[Dict[str, Any]] = None

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: Optional[str]
    last_prediction: Optional[datetime]
    total_predictions: int

class ModelManager:
    """Manages model loading and prediction"""
    
    def __init__(self):
        self.model = None
        self.feature_engineer = None
        self.feature_columns = []
        self.model_version = None
        self.last_prediction_time = None
        self.weather_connector = None
        
    async def load_model(self, model_path: str = "models/lightgbm_model.pkl"):
        """Load model and artifacts"""
        start_time = time.time()
        
        try:
            if not os.path.exists(model_path):
                # Create a simple model for demo if none exists
                logger.warning(f"Model not found at {model_path}, creating demo model...")
                await self.create_demo_model()
            else:
                self.model = joblib.load(model_path)
                self.feature_columns = joblib.load(model_path.replace('.pkl', '_features.pkl'))
                
                self.feature_engineer = FeatureEngineer()
                if os.path.exists(model_path.replace('.pkl', '_scaler.pkl')):
                    self.feature_engineer.load_scaler(model_path.replace('.pkl', '_scaler.pkl'))
                
                # Load model version from metadata
                metadata_path = model_path.replace('.pkl', '_metadata.json')
                if os.path.exists(metadata_path):
                    with open(metadata_path, 'r') as f:
                        metadata = json.load(f)
                        self.model_version = metadata.get('version', 'unknown')
                else:
                    self.model_version = "1.0.0"
            
            # Initialize weather connector (will fail gracefully if no API key)
            try:
                self.weather_connector = WeatherConnector()
            except:
                logger.warning("Weather connector initialization failed - predictions will use synthetic weather")
                self.weather_connector = None
            
            load_time = time.time() - start_time
            model_load_time.set(load_time)
            active_model_version.set(float(self.model_version.split('.')[0]))
            
            logger.info(f"Model loaded successfully in {load_time:.2f}s")
            
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            raise
    
    async def create_demo_model(self):
        """Create a demo model for testing"""
        # Import training module
        from training.train_lightgbm import LightGBMForecaster, create_sample_data
        
        logger.info("Creating demo model...")
        
        # Generate sample data
        df = create_sample_data(n_days=30)
        
        # Train model
        forecaster = LightGBMForecaster()
        X_train, X_test, y_train, y_test = forecaster.prepare_data(df)
        
        # Quick training without hyperparameter search
        forecaster.train(X_train, y_train, X_test, y_test, hyperparameter_search=False)
        
        # Set attributes
        self.model = forecaster.model
        self.feature_engineer = forecaster.feature_engineer
        self.feature_columns = forecaster.feature_columns
        self.model_version = "demo_1.0.0"
        
        logger.info("Demo model created successfully")
    
    def prepare_features(self, timestamp: datetime, location_id: str, 
                        horizon_hours: int, include_weather: bool) -> pd.DataFrame:
        """Prepare features for prediction"""
        
        # Create timestamp range
        timestamps = pd.date_range(start=timestamp, periods=horizon_hours, freq='h')
        
        # Create base dataframe
        df = pd.DataFrame({
            'timestamp': timestamps,
            'location_id': location_id,
            'demand_mwh': 0  # Placeholder, will be predicted
        })
        
        # Add weather data if requested
        if include_weather and self.weather_connector:
            try:
                lat, lon = LocationMapper.get_coordinates(location_id.lower())
                weather_forecast = self.weather_connector.get_forecast(lat, lon, horizon_hours)
                
                # Merge weather data
                weather_forecast['timestamp'] = pd.to_datetime(weather_forecast['timestamp'])
                df = pd.merge(df, weather_forecast, on='timestamp', how='left')
            except:
                # Use synthetic weather if real data fails
                df = self.add_synthetic_weather(df)
        else:
            df = self.add_synthetic_weather(df)
        
        # Apply feature engineering
        df_features = self.feature_engineer.fit_transform(df, 'demand_mwh')
        
        # Select only the features used in training
        if self.feature_columns:
            # Ensure all required columns exist
            for col in self.feature_columns:
                if col not in df_features.columns:
                    df_features[col] = 0  # Add missing columns with default value
            
            df_features = df_features[self.feature_columns]
        
        # Handle missing values
        df_features = df_features.fillna(df_features.mean())
        
        return df_features
    
    def add_synthetic_weather(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add synthetic weather data for demo purposes"""
        n = len(df)
        base_temp = 20
        
        # Generate realistic weather patterns
        df['temp_c'] = base_temp + 10 * np.sin(np.arange(n) * 2 * np.pi / 24) + np.random.normal(0, 2, n)
        df['humidity'] = 50 + 20 * np.sin(np.arange(n) * 2 * np.pi / 12) + np.random.normal(0, 5, n)
        df['wind_speed'] = np.abs(np.random.normal(5, 3, n))
        df['pressure'] = 1013 + np.random.normal(0, 5, n)
        df['clouds'] = np.random.uniform(0, 100, n)
        
        return df
    
    async def predict(self, request: PredictionRequest) -> PredictionResponse:
        """Make prediction for a single request"""
        
        with prediction_latency.time():
            prediction_counter.inc()
            
            # Prepare features
            features = self.prepare_features(
                request.timestamp,
                request.location_id,
                request.horizon_hours,
                request.include_weather
            )
            
            # Make predictions
            predictions_raw = self.model.predict(features, num_iteration=self.model.best_iteration)
            
            # Format predictions
            timestamps = pd.date_range(start=request.timestamp, periods=request.horizon_hours, freq='h')
            predictions = []
            
            for i, (ts, pred) in enumerate(zip(timestamps, predictions_raw)):
                # Add uncertainty bounds (simplified - in production use proper uncertainty quantification)
                uncertainty = 0.1 * pred  # 10% uncertainty
                
                predictions.append({
                    'timestamp': ts.isoformat(),
                    'predicted_demand_mwh': float(pred),
                    'lower_bound_mwh': float(pred - uncertainty),
                    'upper_bound_mwh': float(pred + uncertainty),
                    'hour_ahead': i + 1
                })
            
            # Prepare metadata
            metadata = {
                'model_version': self.model_version,
                'prediction_time': datetime.now().isoformat(),
                'horizon_hours': request.horizon_hours,
                'features_used': len(self.feature_columns),
                'weather_included': request.include_weather
            }
            
            # Add explainability if requested
            explainability = None
            if request.include_explainability:
                explainability = await self.generate_explanations(features, predictions_raw)
            
            self.last_prediction_time = datetime.now()
            
            return PredictionResponse(
                timestamp=request.timestamp,
                location_id=request.location_id,
                predictions=predictions,
                metadata=metadata,
                explainability=explainability
            )
    
    async def generate_explanations(self, features: pd.DataFrame, predictions: np.ndarray) -> Dict[str, Any]:
        """Generate SHAP explanations for predictions"""
        try:
            # Use only first prediction for explanation (to save time)
            explainer = shap.TreeExplainer(self.model)
            shap_values = explainer.shap_values(features.iloc[:1])
            
            # Get feature importance
            feature_importance = pd.DataFrame({
                'feature': self.feature_columns,
                'importance': np.abs(shap_values[0])
            }).sort_values('importance', ascending=False)
            
            # Top 10 features
            top_features = feature_importance.head(10).to_dict('records')
            
            # Generate waterfall plot
            fig, ax = plt.subplots(figsize=(10, 6))
            shap.waterfall_plot(
                shap.Explanation(values=shap_values[0], 
                                base_values=explainer.expected_value,
                                data=features.iloc[0],
                                feature_names=self.feature_columns),
                show=False
            )
            
            # Convert plot to base64
            buffer = BytesIO()
            plt.savefig(buffer, format='png', bbox_inches='tight')
            buffer.seek(0)
            plot_base64 = base64.b64encode(buffer.getvalue()).decode()
            plt.close()
            
            return {
                'top_features': top_features,
                'base_value': float(explainer.expected_value),
                'waterfall_plot': plot_base64
            }
            
        except Exception as e:
            logger.error(f"Failed to generate explanations: {str(e)}")
            return {'error': 'Failed to generate explanations'}


# Global model manager
model_manager = ModelManager()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifecycle"""
    # Startup
    logger.info("Starting Energy Forecast API...")
    await model_manager.load_model()
    yield
    # Shutdown
    logger.info("Shutting down Energy Forecast API...")


# Create FastAPI app
app = FastAPI(
    title="Energy Demand Forecast API",
    description="Real-time energy demand forecasting with explainable AI",
    version="1.0.0",
    lifespan=lifespan
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# API Endpoints

@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint"""
    return {
        "message": "Energy Demand Forecast API",
        "version": "1.0.0",
        "docs": "/docs"
    }


@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy" if model_manager.model is not None else "unhealthy",
        model_loaded=model_manager.model is not None,
        model_version=model_manager.model_version,
        last_prediction=model_manager.last_prediction_time,
        total_predictions=int(prediction_counter._value.get())
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """Single prediction endpoint"""
    
    if model_manager.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        response = await model_manager.predict(request)
        return response
    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict/batch", response_model=List[PredictionResponse])
async def predict_batch(request: BatchPredictionRequest):
    """Batch prediction endpoint"""
    
    if model_manager.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Process predictions in parallel
        tasks = [model_manager.predict(req) for req in request.requests]
        responses = await asyncio.gather(*tasks)
        return responses
    except Exception as e:
        logger.error(f"Batch prediction failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint"""
    return generate_latest(registry)


@app.post("/reload-model")
async def reload_model(model_path: Optional[str] = None):
    """Reload model from disk"""
    try:
        path = model_path or "models/lightgbm_model.pkl"
        await model_manager.load_model(path)
        return {"message": "Model reloaded successfully", "version": model_manager.model_version}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to reload model: {str(e)}")


@app.get("/model/info")
async def model_info():
    """Get model information"""
    
    if model_manager.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "version": model_manager.model_version,
        "features": model_manager.feature_columns[:20],  # First 20 features
        "total_features": len(model_manager.feature_columns),
        "model_type": "LightGBM",
        "last_prediction": model_manager.last_prediction_time
    }


@app.get("/locations")
async def get_locations():
    """Get available locations"""
    return {
        "locations": list(LocationMapper.MAJOR_US_CITIES.keys()),
        "default": "san_francisco"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)