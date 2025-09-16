from sqlalchemy import create_engine, Column, String, Float, DateTime, Integer, Boolean, ForeignKey, Index, JSON
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from datetime import datetime
import os
from dotenv import load_dotenv

load_dotenv()

Base = declarative_base()


class EnergyConsumption(Base):
    """Hourly energy consumption data"""
    __tablename__ = 'energy_consumption'
    
    id = Column(Integer, primary_key=True)
    timestamp = Column(DateTime(timezone=True), nullable=False)
    location_id = Column(String(50), nullable=False)
    demand_mwh = Column(Float, nullable=False)
    actual_mwh = Column(Float)  # For storing actual values when forecasting
    forecast_mwh = Column(Float)  # For storing predictions
    created_at = Column(DateTime, default=datetime.utcnow)
    
    __table_args__ = (
        Index('idx_consumption_timestamp_location', 'timestamp', 'location_id'),
    )


class WeatherData(Base):
    """Hourly weather observations"""
    __tablename__ = 'weather_data'
    
    id = Column(Integer, primary_key=True)
    timestamp = Column(DateTime(timezone=True), nullable=False)
    location_id = Column(String(50), nullable=False)
    temp_c = Column(Float)
    feels_like_c = Column(Float)
    humidity = Column(Float)
    pressure = Column(Float)
    wind_speed = Column(Float)
    wind_deg = Column(Float)
    clouds = Column(Float)
    precipitation = Column(Float)
    uvi = Column(Float)
    visibility = Column(Float)
    dew_point_c = Column(Float)
    cdd = Column(Float)  # Cooling degree days
    hdd = Column(Float)  # Heating degree days
    created_at = Column(DateTime, default=datetime.utcnow)
    
    __table_args__ = (
        Index('idx_weather_timestamp_location', 'timestamp', 'location_id'),
    )


class Events(Base):
    """Special events that might affect energy consumption"""
    __tablename__ = 'events'
    
    id = Column(Integer, primary_key=True)
    event_name = Column(String(200))
    event_type = Column(String(50))  # holiday, sports, conference, etc.
    location_id = Column(String(50))
    start_time = Column(DateTime(timezone=True))
    end_time = Column(DateTime(timezone=True))
    expected_attendance = Column(Integer)
    impact_radius_km = Column(Float)
    source = Column(String(100))
    created_at = Column(DateTime, default=datetime.utcnow)
    
    __table_args__ = (
        Index('idx_events_time_location', 'start_time', 'end_time', 'location_id'),
    )


class FeaturesCache(Base):
    """Pre-computed features for model training"""
    __tablename__ = 'features_cache'
    
    id = Column(Integer, primary_key=True)
    timestamp = Column(DateTime(timezone=True), nullable=False)
    location_id = Column(String(50), nullable=False)
    
    # Lag features
    demand_lag_1h = Column(Float)
    demand_lag_24h = Column(Float)
    demand_lag_168h = Column(Float)  # 1 week
    
    # Rolling statistics
    demand_rolling_mean_3h = Column(Float)
    demand_rolling_mean_24h = Column(Float)
    demand_rolling_std_24h = Column(Float)
    
    # Time features
    hour_of_day = Column(Integer)
    day_of_week = Column(Integer)
    day_of_month = Column(Integer)
    month = Column(Integer)
    quarter = Column(Integer)
    is_weekend = Column(Boolean)
    is_holiday = Column(Boolean)
    
    # Weather features
    temp_c = Column(Float)
    humidity = Column(Float)
    wind_speed = Column(Float)
    temp_lag_1h = Column(Float)
    temp_lag_24h = Column(Float)
    cdd = Column(Float)
    hdd = Column(Float)
    
    # Event features
    event_active = Column(Boolean)
    event_type = Column(String(50))
    expected_attendance = Column(Integer)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    
    __table_args__ = (
        Index('idx_features_timestamp_location', 'timestamp', 'location_id', unique=True),
    )


class ModelArtifacts(Base):
    """Store model versions and metadata"""
    __tablename__ = 'model_artifacts'
    
    id = Column(Integer, primary_key=True)
    model_id = Column(String(100), unique=True)
    model_name = Column(String(100))
    model_type = Column(String(50))  # lightgbm, lstm, tft
    version = Column(String(20))
    
    # Performance metrics
    mae_validation = Column(Float)
    rmse_validation = Column(Float)
    mape_validation = Column(Float)
    
    # Training metadata
    training_start_date = Column(DateTime)
    training_end_date = Column(DateTime)
    validation_start_date = Column(DateTime)
    validation_end_date = Column(DateTime)
    
    # Model parameters
    hyperparameters = Column(JSON)
    feature_columns = Column(JSON)
    
    # Storage paths
    artifact_path = Column(String(500))  # S3 or local path
    mlflow_run_id = Column(String(100))
    
    # Status
    is_production = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    deployed_at = Column(DateTime)


class Predictions(Base):
    """Store model predictions for monitoring"""
    __tablename__ = 'predictions'
    
    id = Column(Integer, primary_key=True)
    model_id = Column(String(100), ForeignKey('model_artifacts.model_id'))
    timestamp = Column(DateTime(timezone=True), nullable=False)
    location_id = Column(String(50), nullable=False)
    
    # Predictions
    prediction_mwh = Column(Float, nullable=False)
    prediction_lower_bound = Column(Float)  # For uncertainty quantification
    prediction_upper_bound = Column(Float)
    
    # Actual value (filled in later for evaluation)
    actual_mwh = Column(Float)
    
    # Metadata
    prediction_made_at = Column(DateTime, default=datetime.utcnow)
    features_used = Column(JSON)  # Store input features for debugging
    
    model = relationship("ModelArtifacts", backref="predictions")
    
    __table_args__ = (
        Index('idx_predictions_timestamp_location', 'timestamp', 'location_id'),
        Index('idx_predictions_model', 'model_id'),
    )


class DataQuality(Base):
    """Track data quality metrics"""
    __tablename__ = 'data_quality'
    
    id = Column(Integer, primary_key=True)
    check_timestamp = Column(DateTime, default=datetime.utcnow)
    table_name = Column(String(50))
    location_id = Column(String(50))
    
    # Quality metrics
    missing_values_count = Column(Integer)
    outliers_count = Column(Integer)
    duplicate_count = Column(Integer)
    
    # Data freshness
    latest_record_timestamp = Column(DateTime)
    data_lag_hours = Column(Float)
    
    # Anomalies detected
    anomalies = Column(JSON)
    
    quality_score = Column(Float)  # 0-100 score


def get_database_url():
    """Get database URL from environment or use default"""
    return os.getenv(
        'DATABASE_URL',
        'postgresql://postgres:password@localhost:5432/energy_forecast'
    )


def init_database():
    """Initialize database and create tables"""
    engine = create_engine(get_database_url())
    Base.metadata.create_all(engine)
    return engine


def get_session():
    """Get database session"""
    engine = init_database()
    Session = sessionmaker(bind=engine)
    return Session()


if __name__ == "__main__":
    # Create tables
    print("Initializing database schema...")
    engine = init_database()
    print(f"Database initialized at: {get_database_url()}")
    
    # List all tables
    print("\nCreated tables:")
    for table in Base.metadata.tables:
        print(f"  - {table}")