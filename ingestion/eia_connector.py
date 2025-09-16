import os
import requests
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional, Dict, List
import json
from dotenv import load_dotenv

load_dotenv()


class EIAConnector:
    """
    Connector for U.S. Energy Information Administration (EIA) API
    Fetches real electricity demand data at regional/utility level
    """
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv('EIA_API_KEY')
        if not self.api_key:
            raise ValueError("EIA API key required. Get one at https://www.eia.gov/opendata/")
        
        self.base_url = "https://api.eia.gov/v2"
        self.session = requests.Session()
        self.session.headers.update({
            'X-API-KEY': self.api_key
        })
    
    def get_electricity_demand(
        self,
        region: str = "CAL",  # California region as default
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        frequency: str = "hourly"
    ) -> pd.DataFrame:
        """
        Fetch hourly electricity demand data for a specific region
        
        Args:
            region: EIA region code (e.g., 'CAL', 'NY', 'TEX')
            start_date: Start date for data
            end_date: End date for data
            frequency: Data frequency ('hourly' or 'daily')
        
        Returns:
            DataFrame with timestamp and demand in MWh
        """
        
        # Default to last 30 days if no dates provided
        if not end_date:
            end_date = datetime.now()
        if not start_date:
            start_date = end_date - timedelta(days=30)
        
        # EIA API endpoint for electricity grid monitor
        endpoint = f"{self.base_url}/electricity/rto/region-data/data/"
        
        params = {
            'frequency': frequency,
            'data[0]': 'value',
            'facets[respondent][]': region,
            'facets[type][]': 'D',  # Demand
            'start': start_date.strftime('%Y-%m-%dT%H'),
            'end': end_date.strftime('%Y-%m-%dT%H'),
            'sort[0][column]': 'period',
            'sort[0][direction]': 'asc',
            'offset': 0,
            'length': 5000
        }
        
        all_data = []
        
        while True:
            response = self.session.get(endpoint, params=params)
            response.raise_for_status()
            
            data = response.json()
            
            if 'response' in data and 'data' in data['response']:
                records = data['response']['data']
                if not records:
                    break
                    
                all_data.extend(records)
                
                # Check if there are more pages
                if len(records) < 5000:
                    break
                    
                params['offset'] += 5000
            else:
                break
        
        # Convert to DataFrame
        if all_data:
            df = pd.DataFrame(all_data)
            df['timestamp'] = pd.to_datetime(df['period'])
            df['demand_mwh'] = df['value'].astype(float)
            df['location_id'] = region
            
            return df[['timestamp', 'location_id', 'demand_mwh']].sort_values('timestamp')
        
        return pd.DataFrame()
    
    def get_available_regions(self) -> List[Dict[str, str]]:
        """
        Get list of available regions with their codes
        """
        endpoint = f"{self.base_url}/electricity/rto/region-data/facet/respondent"
        
        response = self.session.get(endpoint)
        response.raise_for_status()
        
        data = response.json()
        
        if 'response' in data and 'facets' in data['response']:
            return [
                {'code': facet['id'], 'name': facet['name']}
                for facet in data['response']['facets']
            ]
        
        return []
    
    def get_generation_mix(
        self,
        region: str,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None
    ) -> pd.DataFrame:
        """
        Get generation mix data (solar, wind, nuclear, etc.) for a region
        """
        if not end_date:
            end_date = datetime.now()
        if not start_date:
            start_date = end_date - timedelta(days=7)
        
        endpoint = f"{self.base_url}/electricity/rto/fuel-type-data/data/"
        
        params = {
            'frequency': 'hourly',
            'data[0]': 'value',
            'facets[respondent][]': region,
            'start': start_date.strftime('%Y-%m-%dT%H'),
            'end': end_date.strftime('%Y-%m-%dT%H'),
            'sort[0][column]': 'period',
            'sort[0][direction]': 'asc'
        }
        
        response = self.session.get(endpoint, params=params)
        response.raise_for_status()
        
        data = response.json()
        
        if 'response' in data and 'data' in data['response']:
            df = pd.DataFrame(data['response']['data'])
            df['timestamp'] = pd.to_datetime(df['period'])
            df['generation_mwh'] = df['value'].astype(float)
            df['fuel_type'] = df['fueltype']
            
            return df[['timestamp', 'fuel_type', 'generation_mwh']].sort_values('timestamp')
        
        return pd.DataFrame()


if __name__ == "__main__":
    # Example usage
    connector = EIAConnector()
    
    # Get available regions
    print("Available regions:")
    regions = connector.get_available_regions()
    for region in regions[:5]:
        print(f"  {region['code']}: {region['name']}")
    
    # Fetch demand data for California
    print("\nFetching California electricity demand...")
    demand_df = connector.get_electricity_demand(
        region="CAL",
        start_date=datetime.now() - timedelta(days=7)
    )
    
    if not demand_df.empty:
        print(f"Retrieved {len(demand_df)} hourly records")
        print(demand_df.head())
        
        # Save to CSV
        demand_df.to_csv('data/eia_demand_sample.csv', index=False)
        print("Data saved to data/eia_demand_sample.csv")