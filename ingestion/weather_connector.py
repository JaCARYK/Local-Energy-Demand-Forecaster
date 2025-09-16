import os
import requests
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional, Dict, List, Tuple
import json
from dotenv import load_dotenv

load_dotenv()


class WeatherConnector:
    """
    Connector for weather data from OpenWeatherMap and NOAA
    Weather is crucial for energy demand forecasting (temperature drives AC/heating load)
    """
    
    def __init__(self, api_key: Optional[str] = None, source: str = "openweather"):
        self.source = source
        
        if source == "openweather":
            self.api_key = api_key or os.getenv('OPENWEATHER_API_KEY')
            if not self.api_key:
                raise ValueError("OpenWeatherMap API key required. Get one at https://openweathermap.org/api")
            self.base_url = "https://api.openweathermap.org/data/3.0"
        elif source == "noaa":
            self.api_key = api_key or os.getenv('NOAA_API_KEY')
            if not self.api_key:
                raise ValueError("NOAA API key required. Get one at https://www.ncdc.noaa.gov/cdo-web/token")
            self.base_url = "https://www.ncei.noaa.gov/cdo-web/api/v2"
        
        self.session = requests.Session()
    
    def get_historical_weather_openweather(
        self,
        lat: float,
        lon: float,
        start_date: datetime,
        end_date: datetime
    ) -> pd.DataFrame:
        """
        Get historical hourly weather data from OpenWeatherMap
        
        Args:
            lat: Latitude
            lon: Longitude
            start_date: Start date
            end_date: End date
        
        Returns:
            DataFrame with hourly weather data
        """
        
        all_data = []
        current_date = start_date
        
        # OpenWeatherMap allows max 1 year of historical data per request
        while current_date < end_date:
            chunk_end = min(current_date + timedelta(days=5), end_date)
            
            params = {
                'lat': lat,
                'lon': lon,
                'type': 'hour',
                'start': int(current_date.timestamp()),
                'end': int(chunk_end.timestamp()),
                'appid': self.api_key
            }
            
            # Historical weather endpoint
            endpoint = f"https://api.openweathermap.org/data/2.5/onecall/timemachine"
            
            response = self.session.get(endpoint, params=params)
            
            if response.status_code == 200:
                data = response.json()
                
                for hour_data in data.get('hourly', []):
                    all_data.append({
                        'timestamp': datetime.fromtimestamp(hour_data['dt']),
                        'temp_c': hour_data['temp'] - 273.15,  # Convert from Kelvin
                        'feels_like_c': hour_data['feels_like'] - 273.15,
                        'humidity': hour_data['humidity'],
                        'pressure': hour_data['pressure'],
                        'wind_speed': hour_data['wind_speed'],
                        'wind_deg': hour_data.get('wind_deg', 0),
                        'clouds': hour_data['clouds'],
                        'uvi': hour_data.get('uvi', 0),
                        'visibility': hour_data.get('visibility', 10000),
                        'dew_point_c': hour_data['dew_point'] - 273.15
                    })
            
            current_date = chunk_end + timedelta(hours=1)
        
        return pd.DataFrame(all_data)
    
    def get_current_weather(self, lat: float, lon: float) -> Dict:
        """
        Get current weather conditions
        """
        endpoint = "https://api.openweathermap.org/data/2.5/weather"
        
        params = {
            'lat': lat,
            'lon': lon,
            'appid': self.api_key,
            'units': 'metric'
        }
        
        response = self.session.get(endpoint, params=params)
        response.raise_for_status()
        
        data = response.json()
        
        return {
            'timestamp': datetime.now(),
            'temp_c': data['main']['temp'],
            'feels_like_c': data['main']['feels_like'],
            'humidity': data['main']['humidity'],
            'pressure': data['main']['pressure'],
            'wind_speed': data['wind']['speed'],
            'wind_deg': data['wind'].get('deg', 0),
            'clouds': data['clouds']['all'],
            'description': data['weather'][0]['description']
        }
    
    def get_forecast(self, lat: float, lon: float, hours: int = 48) -> pd.DataFrame:
        """
        Get hourly weather forecast
        """
        endpoint = "https://api.openweathermap.org/data/2.5/forecast"
        
        params = {
            'lat': lat,
            'lon': lon,
            'appid': self.api_key,
            'units': 'metric',
            'cnt': min(hours // 3, 40)  # API returns 3-hour intervals, max 40
        }
        
        response = self.session.get(endpoint, params=params)
        response.raise_for_status()
        
        data = response.json()
        
        forecast_data = []
        for item in data['list']:
            forecast_data.append({
                'timestamp': datetime.fromtimestamp(item['dt']),
                'temp_c': item['main']['temp'],
                'feels_like_c': item['main']['feels_like'],
                'humidity': item['main']['humidity'],
                'pressure': item['main']['pressure'],
                'wind_speed': item['wind']['speed'],
                'wind_deg': item['wind'].get('deg', 0),
                'clouds': item['clouds']['all'],
                'pop': item.get('pop', 0) * 100,  # Probability of precipitation
                'rain_3h': item.get('rain', {}).get('3h', 0),
                'description': item['weather'][0]['description']
            })
        
        return pd.DataFrame(forecast_data)
    
    def get_noaa_historical(
        self,
        station_id: str,
        start_date: datetime,
        end_date: datetime
    ) -> pd.DataFrame:
        """
        Get historical weather from NOAA
        More reliable for US locations, includes more detailed data
        """
        
        endpoint = f"{self.base_url}/data"
        
        self.session.headers.update({
            'token': self.api_key
        })
        
        params = {
            'datasetid': 'GHCND',  # Daily summaries
            'stationid': station_id,
            'startdate': start_date.strftime('%Y-%m-%d'),
            'enddate': end_date.strftime('%Y-%m-%d'),
            'units': 'metric',
            'limit': 1000
        }
        
        response = self.session.get(endpoint, params=params)
        response.raise_for_status()
        
        data = response.json()
        
        # Process NOAA data format
        records = []
        for result in data.get('results', []):
            records.append({
                'date': pd.to_datetime(result['date']),
                'datatype': result['datatype'],
                'value': result['value']
            })
        
        if records:
            df = pd.DataFrame(records)
            # Pivot to get datatypes as columns
            df_pivot = df.pivot(index='date', columns='datatype', values='value')
            df_pivot.reset_index(inplace=True)
            
            # Rename common columns
            column_mapping = {
                'TMAX': 'temp_max_c',
                'TMIN': 'temp_min_c',
                'TAVG': 'temp_avg_c',
                'PRCP': 'precipitation_mm',
                'SNOW': 'snow_mm',
                'AWND': 'wind_speed_avg'
            }
            
            df_pivot.rename(columns=column_mapping, inplace=True)
            
            return df_pivot
        
        return pd.DataFrame()
    
    def calculate_degree_days(self, weather_df: pd.DataFrame, base_temp: float = 18.0) -> pd.DataFrame:
        """
        Calculate heating and cooling degree days
        Important feature for energy demand prediction
        """
        df = weather_df.copy()
        
        if 'temp_c' in df.columns:
            # Cooling degree days (when temp > base_temp, AC is needed)
            df['cdd'] = (df['temp_c'] - base_temp).clip(lower=0)
            
            # Heating degree days (when temp < base_temp, heating is needed)
            df['hdd'] = (base_temp - df['temp_c']).clip(lower=0)
        
        return df


class LocationMapper:
    """
    Maps between cities/regions and coordinates for weather data
    """
    
    MAJOR_US_CITIES = {
        'san_francisco': {'lat': 37.7749, 'lon': -122.4194, 'eia_region': 'CAL'},
        'los_angeles': {'lat': 34.0522, 'lon': -118.2437, 'eia_region': 'CAL'},
        'new_york': {'lat': 40.7128, 'lon': -74.0060, 'eia_region': 'NY'},
        'chicago': {'lat': 41.8781, 'lon': -87.6298, 'eia_region': 'MIDA'},
        'houston': {'lat': 29.7604, 'lon': -95.3698, 'eia_region': 'TEX'},
        'phoenix': {'lat': 33.4484, 'lon': -112.0740, 'eia_region': 'SW'},
        'philadelphia': {'lat': 39.9526, 'lon': -75.1652, 'eia_region': 'MIDA'},
        'san_antonio': {'lat': 29.4241, 'lon': -98.4936, 'eia_region': 'TEX'},
        'san_diego': {'lat': 32.7157, 'lon': -117.1611, 'eia_region': 'CAL'},
        'dallas': {'lat': 32.7767, 'lon': -96.7970, 'eia_region': 'TEX'},
        'boston': {'lat': 42.3601, 'lon': -71.0589, 'eia_region': 'ISNE'},
        'seattle': {'lat': 47.6062, 'lon': -122.3321, 'eia_region': 'NW'},
        'denver': {'lat': 39.7392, 'lon': -104.9903, 'eia_region': 'NW'},
        'miami': {'lat': 25.7617, 'lon': -80.1918, 'eia_region': 'FLA'}
    }
    
    @classmethod
    def get_coordinates(cls, city: str) -> Tuple[float, float]:
        """Get lat/lon for a city"""
        city_data = cls.MAJOR_US_CITIES.get(city.lower().replace(' ', '_'))
        if city_data:
            return city_data['lat'], city_data['lon']
        raise ValueError(f"City {city} not found in database")
    
    @classmethod
    def get_eia_region(cls, city: str) -> str:
        """Get EIA region code for a city"""
        city_data = cls.MAJOR_US_CITIES.get(city.lower().replace(' ', '_'))
        if city_data:
            return city_data['eia_region']
        raise ValueError(f"City {city} not found in database")


if __name__ == "__main__":
    # Example usage
    weather = WeatherConnector()
    
    # Get coordinates for San Francisco
    lat, lon = LocationMapper.get_coordinates('san_francisco')
    
    print(f"Getting weather for San Francisco (lat={lat}, lon={lon})")
    
    # Get current weather
    current = weather.get_current_weather(lat, lon)
    print(f"\nCurrent weather: {current['temp_c']:.1f}°C, {current['description']}")
    
    # Get forecast
    forecast_df = weather.get_forecast(lat, lon, hours=48)
    print(f"\n48-hour forecast: {len(forecast_df)} records")
    print(forecast_df[['timestamp', 'temp_c', 'humidity', 'wind_speed']].head())
    
    # Calculate degree days
    forecast_with_dd = weather.calculate_degree_days(forecast_df)
    print("\nDegree days calculated:")
    print(forecast_with_dd[['timestamp', 'temp_c', 'cdd', 'hdd']].head())