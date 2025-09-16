from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.providers.postgres.operators.postgres import PostgresOperator
from airflow.providers.postgres.hooks.postgres import PostgresHook
from airflow.operators.bash import BashOperator
from airflow.utils.dates import days_ago
from airflow.utils.task_group import TaskGroup
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import os
import sys
import json
import logging

# Add project path
sys.path.append('/opt/airflow/dags')

# Default arguments
default_args = {
    'owner': 'energy_forecast',
    'depends_on_past': False,
    'start_date': days_ago(1),
    'email_on_failure': True,
    'email_on_retry': False,
    'email': ['admin@energyforecast.com'],
    'retries': 2,
    'retry_delay': timedelta(minutes=5),
}

# Create DAG
dag = DAG(
    'energy_demand_pipeline',
    default_args=default_args,
    description='Energy demand data ingestion, feature engineering, and model training pipeline',
    schedule_interval='@hourly',  # Run every hour
    catchup=False,
    max_active_runs=1,
    tags=['energy', 'ml', 'production'],
)


def ingest_eia_data(**context):
    """
    Ingest electricity demand data from EIA API
    """
    from ingestion.eia_connector import EIAConnector
    from data.database_schema import get_session, EnergyConsumption
    
    try:
        # Initialize connector
        connector = EIAConnector()
        
        # Get execution date from Airflow context
        execution_date = context['execution_date']
        
        # Fetch data for the past 24 hours
        end_date = execution_date
        start_date = execution_date - timedelta(hours=24)
        
        # Get data for multiple regions
        regions = ['CAL', 'NY', 'TEX', 'FLA']
        all_data = []
        
        for region in regions:
            try:
                df = connector.get_electricity_demand(
                    region=region,
                    start_date=start_date,
                    end_date=end_date,
                    frequency='hourly'
                )
                
                if not df.empty:
                    all_data.append(df)
                    logging.info(f"Fetched {len(df)} records for region {region}")
            except Exception as e:
                logging.warning(f"Failed to fetch data for region {region}: {str(e)}")
        
        if all_data:
            # Combine all data
            combined_df = pd.concat(all_data, ignore_index=True)
            
            # Save to database
            session = get_session()
            
            for _, row in combined_df.iterrows():
                record = EnergyConsumption(
                    timestamp=row['timestamp'],
                    location_id=row['location_id'],
                    demand_mwh=row['demand_mwh']
                )
                session.merge(record)  # Use merge to handle duplicates
            
            session.commit()
            session.close()
            
            logging.info(f"Ingested {len(combined_df)} total records")
            
            # Push data to XCom for next tasks
            context['task_instance'].xcom_push(key='records_ingested', value=len(combined_df))
            
        else:
            logging.warning("No data fetched from EIA")
            
    except Exception as e:
        logging.error(f"EIA data ingestion failed: {str(e)}")
        # Don't fail the DAG, use synthetic data as fallback
        context['task_instance'].xcom_push(key='use_synthetic', value=True)


def ingest_weather_data(**context):
    """
    Ingest weather data from OpenWeatherMap
    """
    from ingestion.weather_connector import WeatherConnector, LocationMapper
    from data.database_schema import get_session, WeatherData
    
    try:
        # Initialize connector
        weather = WeatherConnector()
        
        # Get execution date
        execution_date = context['execution_date']
        
        # Cities to fetch weather for
        cities = ['san_francisco', 'los_angeles', 'new_york', 'houston', 'miami']
        
        session = get_session()
        records_added = 0
        
        for city in cities:
            try:
                # Get coordinates
                lat, lon = LocationMapper.get_coordinates(city)
                eia_region = LocationMapper.get_eia_region(city)
                
                # Get current weather
                current = weather.get_current_weather(lat, lon)
                
                # Get forecast
                forecast_df = weather.get_forecast(lat, lon, hours=48)
                
                # Add degree days
                forecast_df = weather.calculate_degree_days(forecast_df)
                
                # Save to database
                for _, row in forecast_df.iterrows():
                    record = WeatherData(
                        timestamp=row['timestamp'],
                        location_id=eia_region,
                        temp_c=row.get('temp_c'),
                        feels_like_c=row.get('feels_like_c'),
                        humidity=row.get('humidity'),
                        pressure=row.get('pressure'),
                        wind_speed=row.get('wind_speed'),
                        wind_deg=row.get('wind_deg'),
                        clouds=row.get('clouds'),
                        precipitation=row.get('rain_3h', 0),
                        cdd=row.get('cdd', 0),
                        hdd=row.get('hdd', 0)
                    )
                    session.merge(record)
                    records_added += 1
                
                logging.info(f"Fetched weather data for {city}")
                
            except Exception as e:
                logging.warning(f"Failed to fetch weather for {city}: {str(e)}")
        
        session.commit()
        session.close()
        
        logging.info(f"Ingested {records_added} weather records")
        context['task_instance'].xcom_push(key='weather_records', value=records_added)
        
    except Exception as e:
        logging.error(f"Weather data ingestion failed: {str(e)}")
        # Continue without weather data


def compute_features(**context):
    """
    Compute features for model training
    """
    from features.feature_engineering import FeatureEngineer
    from data.database_schema import get_session, EnergyConsumption, WeatherData, FeaturesCache
    
    try:
        session = get_session()
        
        # Get recent data
        execution_date = context['execution_date']
        start_date = execution_date - timedelta(days=7)  # Get last week for features
        
        # Query energy consumption data
        consumption_query = session.query(EnergyConsumption).filter(
            EnergyConsumption.timestamp >= start_date,
            EnergyConsumption.timestamp <= execution_date
        )
        
        consumption_df = pd.read_sql(consumption_query.statement, session.bind)
        
        if consumption_df.empty:
            logging.warning("No consumption data found")
            return
        
        # Query weather data
        weather_query = session.query(WeatherData).filter(
            WeatherData.timestamp >= start_date,
            WeatherData.timestamp <= execution_date
        )
        
        weather_df = pd.read_sql(weather_query.statement, session.bind)
        
        # Initialize feature engineer
        fe = FeatureEngineer()
        
        # Compute features
        features_df = fe.fit_transform(
            consumption_df,
            target_col='demand_mwh',
            weather_df=weather_df if not weather_df.empty else None
        )
        
        # Save computed features to cache
        for _, row in features_df.iterrows():
            # Select feature columns to save
            feature_record = FeaturesCache(
                timestamp=row['timestamp'],
                location_id=row['location_id'],
                demand_lag_1h=row.get('demand_mwh_lag_1h'),
                demand_lag_24h=row.get('demand_mwh_lag_24h'),
                demand_lag_168h=row.get('demand_mwh_lag_168h'),
                demand_rolling_mean_3h=row.get('demand_mwh_rolling_mean_3h'),
                demand_rolling_mean_24h=row.get('demand_mwh_rolling_mean_24h'),
                demand_rolling_std_24h=row.get('demand_mwh_rolling_std_24h'),
                hour_of_day=row.get('hour'),
                day_of_week=row.get('day_of_week'),
                day_of_month=row.get('day_of_month'),
                month=row.get('month'),
                quarter=row.get('quarter'),
                is_weekend=row.get('is_weekend', False),
                is_holiday=row.get('is_holiday', False),
                temp_c=row.get('temp_c'),
                humidity=row.get('humidity'),
                wind_speed=row.get('wind_speed'),
                temp_lag_1h=row.get('temp_lag_1h'),
                temp_lag_24h=row.get('temp_lag_24h'),
                cdd=row.get('cdd'),
                hdd=row.get('hdd'),
                event_active=row.get('event_active', False)
            )
            session.merge(feature_record)
        
        session.commit()
        session.close()
        
        logging.info(f"Computed features for {len(features_df)} records")
        context['task_instance'].xcom_push(key='features_computed', value=len(features_df))
        
    except Exception as e:
        logging.error(f"Feature computation failed: {str(e)}")
        raise


def train_model(**context):
    """
    Train or retrain the model with new data
    """
    from training.train_lightgbm import LightGBMForecaster
    from data.database_schema import get_session, EnergyConsumption, ModelArtifacts
    import mlflow
    
    try:
        # Check if we have enough data
        session = get_session()
        
        # Get training data (last 30 days)
        execution_date = context['execution_date']
        start_date = execution_date - timedelta(days=30)
        
        query = session.query(EnergyConsumption).filter(
            EnergyConsumption.timestamp >= start_date,
            EnergyConsumption.timestamp <= execution_date
        )
        
        df = pd.read_sql(query.statement, session.bind)
        
        if len(df) < 100:  # Need minimum data for training
            logging.warning(f"Insufficient data for training: {len(df)} records")
            return
        
        # Initialize forecaster
        forecaster = LightGBMForecaster(experiment_name="energy_forecast_production")
        
        # Prepare data
        X_train, X_test, y_train, y_test = forecaster.prepare_data(df, test_size=0.2)
        
        # Train model (without hyperparameter search for speed in production)
        model, test_mae, test_mape = forecaster.train(
            X_train, y_train, X_test, y_test,
            hyperparameter_search=False
        )
        
        # Save model artifacts
        model_id = f"lgbm_{execution_date.strftime('%Y%m%d_%H%M%S')}"
        model_path = f"/opt/airflow/models/{model_id}.pkl"
        forecaster.save_model(model_path)
        
        # Record model in database
        model_record = ModelArtifacts(
            model_id=model_id,
            model_name="LightGBM Energy Forecaster",
            model_type="lightgbm",
            version="1.0.0",
            mae_validation=test_mae,
            mape_validation=test_mape,
            training_start_date=start_date,
            training_end_date=execution_date,
            validation_start_date=execution_date - timedelta(days=6),
            validation_end_date=execution_date,
            hyperparameters=json.dumps(forecaster.best_params or {}),
            feature_columns=json.dumps(forecaster.feature_columns[:50]),  # Store first 50
            artifact_path=model_path,
            mlflow_run_id=mlflow.active_run().info.run_id if mlflow.active_run() else None,
            is_production=False  # Will be promoted after evaluation
        )
        
        session.add(model_record)
        session.commit()
        session.close()
        
        logging.info(f"Model trained successfully: MAE={test_mae:.2f}, MAPE={test_mape:.2f}%")
        context['task_instance'].xcom_push(key='model_id', value=model_id)
        context['task_instance'].xcom_push(key='model_mae', value=test_mae)
        
    except Exception as e:
        logging.error(f"Model training failed: {str(e)}")
        raise


def evaluate_model(**context):
    """
    Evaluate model performance and decide on deployment
    """
    from data.database_schema import get_session, ModelArtifacts
    
    try:
        # Get model ID from previous task
        model_id = context['task_instance'].xcom_pull(key='model_id')
        model_mae = context['task_instance'].xcom_pull(key='model_mae')
        
        if not model_id:
            logging.warning("No model ID found")
            return
        
        session = get_session()
        
        # Get current production model
        production_model = session.query(ModelArtifacts).filter(
            ModelArtifacts.is_production == True
        ).first()
        
        # Compare performance
        should_deploy = False
        
        if not production_model:
            # No production model, deploy this one
            should_deploy = True
            logging.info("No production model found, deploying new model")
        elif model_mae < production_model.mae_validation * 0.95:  # 5% improvement threshold
            should_deploy = True
            logging.info(f"New model improves MAE by {(1 - model_mae/production_model.mae_validation)*100:.1f}%")
        else:
            logging.info(f"New model MAE ({model_mae:.2f}) not better than production ({production_model.mae_validation:.2f})")
        
        if should_deploy:
            # Mark old model as non-production
            if production_model:
                production_model.is_production = False
            
            # Mark new model as production
            new_model = session.query(ModelArtifacts).filter(
                ModelArtifacts.model_id == model_id
            ).first()
            
            if new_model:
                new_model.is_production = True
                new_model.deployed_at = datetime.now()
                
                session.commit()
                logging.info(f"Model {model_id} promoted to production")
                context['task_instance'].xcom_push(key='deploy_model', value=True)
            else:
                logging.error(f"Model {model_id} not found in database")
        
        session.close()
        
    except Exception as e:
        logging.error(f"Model evaluation failed: {str(e)}")
        raise


def deploy_model(**context):
    """
    Deploy model to production server
    """
    deploy = context['task_instance'].xcom_pull(key='deploy_model')
    
    if not deploy:
        logging.info("Model deployment skipped")
        return
    
    model_id = context['task_instance'].xcom_pull(key='model_id')
    
    # In production, this would:
    # 1. Build new Docker image with model
    # 2. Push to container registry
    # 3. Update Kubernetes deployment
    # 4. Perform health checks
    
    logging.info(f"Deploying model {model_id} to production")
    
    # For demo, just copy model to serving directory
    import shutil
    
    src = f"/opt/airflow/models/{model_id}.pkl"
    dst = "/opt/airflow/models/production_model.pkl"
    
    if os.path.exists(src):
        shutil.copy(src, dst)
        logging.info(f"Model copied to production location")


def data_quality_check(**context):
    """
    Check data quality and alert on issues
    """
    from data.database_schema import get_session, DataQuality, EnergyConsumption
    
    try:
        session = get_session()
        execution_date = context['execution_date']
        
        # Check data freshness
        latest_record = session.query(EnergyConsumption).order_by(
            EnergyConsumption.timestamp.desc()
        ).first()
        
        if latest_record:
            data_lag = (execution_date - latest_record.timestamp).total_seconds() / 3600
            
            # Check for missing values in last 24 hours
            start_check = execution_date - timedelta(hours=24)
            recent_data = session.query(EnergyConsumption).filter(
                EnergyConsumption.timestamp >= start_check
            ).all()
            
            missing_count = 0
            if recent_data:
                df = pd.DataFrame([{
                    'timestamp': r.timestamp,
                    'demand_mwh': r.demand_mwh
                } for r in recent_data])
                
                missing_count = df['demand_mwh'].isna().sum()
            
            # Record quality metrics
            quality_record = DataQuality(
                check_timestamp=execution_date,
                table_name='energy_consumption',
                location_id='ALL',
                missing_values_count=missing_count,
                latest_record_timestamp=latest_record.timestamp,
                data_lag_hours=data_lag,
                quality_score=100 - (missing_count * 5) - (min(data_lag, 10) * 5)
            )
            
            session.add(quality_record)
            session.commit()
            
            # Alert if quality issues
            if data_lag > 3:
                logging.warning(f"Data lag detected: {data_lag:.1f} hours")
            
            if missing_count > 5:
                logging.warning(f"Missing values detected: {missing_count} records")
        
        session.close()
        
    except Exception as e:
        logging.error(f"Data quality check failed: {str(e)}")


# Define tasks

# Data ingestion tasks
with TaskGroup("data_ingestion", dag=dag) as data_ingestion:
    
    ingest_eia = PythonOperator(
        task_id='ingest_eia_data',
        python_callable=ingest_eia_data,
        provide_context=True,
    )
    
    ingest_weather = PythonOperator(
        task_id='ingest_weather_data',
        python_callable=ingest_weather_data,
        provide_context=True,
    )
    
    [ingest_eia, ingest_weather]

# Feature engineering
feature_engineering = PythonOperator(
    task_id='compute_features',
    python_callable=compute_features,
    provide_context=True,
    dag=dag,
)

# Model training and evaluation
with TaskGroup("model_pipeline", dag=dag) as model_pipeline:
    
    train = PythonOperator(
        task_id='train_model',
        python_callable=train_model,
        provide_context=True,
    )
    
    evaluate = PythonOperator(
        task_id='evaluate_model',
        python_callable=evaluate_model,
        provide_context=True,
    )
    
    deploy = PythonOperator(
        task_id='deploy_model',
        python_callable=deploy_model,
        provide_context=True,
    )
    
    train >> evaluate >> deploy

# Data quality checks
quality_check = PythonOperator(
    task_id='data_quality_check',
    python_callable=data_quality_check,
    provide_context=True,
    dag=dag,
)

# Define dependencies
data_ingestion >> feature_engineering >> model_pipeline
data_ingestion >> quality_check