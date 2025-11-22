"""
Data loaders for global health indicators from WHO GHO, World Bank, and OWID.
"""

import io
import os
import time
import json
import requests
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')


class HealthDataLoader:
    """Unified interface for loading health data from multiple sources."""
    
    def __init__(
        self,
        cache_dir: str = "./data/cache",
        timeout: int = 60,
        max_retries: int = 3,
        backoff_factor: float = 2.0
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
        self.session = requests.Session()
        
    def load_indicator(
        self,
        indicator: str,
        source: str,
        countries: Optional[List[str]] = None,
        start_year: int = 1990,
        end_year: int = 2020
    ) -> pd.DataFrame:
        """
        Load health indicator data.
        
        Args:
            indicator: Indicator code (e.g., 'TB_INCIDENCE', 'SH.DYN.MORT')
            source: Data source ('WHO_GHO', 'WORLD_BANK', 'OWID')
            countries: List of ISO3 country codes (None = all available)
            start_year: Start year for time range
            end_year: End year for time range
            
        Returns:
            DataFrame with columns: country, year, value
        """
        cache_file = self.cache_dir / f"{source}_{indicator}_{start_year}_{end_year}.parquet"
        
        if cache_file.exists():
            print(f"Loading cached data from {cache_file}")
            df = pd.read_parquet(cache_file)
        else:
            print(f"Fetching {indicator} from {source}...")
            if source == 'WHO_GHO':
                df = self._fetch_who_gho(indicator, countries, start_year, end_year)
            elif source == 'WORLD_BANK':
                df = self._fetch_world_bank(indicator, countries, start_year, end_year)
            elif source == 'OWID':
                df = self._fetch_owid(indicator, countries, start_year, end_year)
            else:
                raise ValueError(f"Unknown source: {source}")
            
            df.to_parquet(cache_file)
            print(f"Cached to {cache_file}")
        
        if countries is not None:
            df = df[df['country'].isin(countries)]
            
        return df
    
    def _request_with_retry(self, url: str, params: Optional[Dict] = None) -> requests.Response:
        """Perform HTTP GET with retries and exponential backoff."""
        last_error: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.session.get(url, params=params, timeout=self.timeout)
                response.raise_for_status()
                return response
            except requests.RequestException as exc:
                last_error = exc
                if attempt == self.max_retries:
                    break
                wait_time = self.backoff_factor ** (attempt - 1)
                print(f"Request to {url} failed ({exc}). Retrying in {wait_time:.1f}s ({attempt}/{self.max_retries})")
                time.sleep(wait_time)
        raise last_error or RuntimeError(f"Failed to fetch {url}")
    
    def _fetch_who_gho(
        self,
        indicator: str,
        countries: Optional[List[str]],
        start_year: int,
        end_year: int
    ) -> pd.DataFrame:
        """Fetch data from WHO Global Health Observatory."""
        base_url = "https://ghoapi.azureedge.net/api"
        
        # Map common indicator names to actual API endpoint names
        indicator_mapping = {
            "TB_INCIDENCE": "TB_e_inc_num",  # TB estimated incidence (number)
            "TB_INCIDENCE_RATE": "TB_e_inc_100k",  # TB estimated incidence (per 100k)
        }
        
        # Use mapped indicator if available, otherwise use the provided indicator
        api_indicator = indicator_mapping.get(indicator, indicator)
        
        # Fetch indicator data
        url = f"{base_url}/{api_indicator}"
        params = {
            "$filter": f"TimeDim ge {start_year} and TimeDim le {end_year}"
        }
        
        response = self._request_with_retry(url, params=params)
        data = response.json()
        records = []
        
        for item in data.get('value', []):
            try:
                country = item.get('SpatialDim', '')
                year = int(item.get('TimeDim', 0))
                value = float(item.get('NumericValue', np.nan))
                
                if not np.isnan(value) and country:
                    records.append({
                        'country': country,
                        'year': year,
                        'value': value
                    })
            except (ValueError, TypeError):
                continue
        
        df = pd.DataFrame(records)
        return df
    
    def _fetch_world_bank(
        self,
        indicator: str,
        countries: Optional[List[str]],
        start_year: int,
        end_year: int
    ) -> pd.DataFrame:
        """Fetch data from World Bank WDI."""
        base_url = "https://api.worldbank.org/v2"
        
        # Get all countries if not specified
        if countries is None:
            countries_url = f"{base_url}/country?format=json&per_page=300"
            response = self._request_with_retry(countries_url)
            countries_data = response.json()[1]
            countries = [c['id'] for c in countries_data if c['capitalCity']]
        
        records = []
        
        for country in countries:
            url = f"{base_url}/country/{country}/indicator/{indicator}"
            params = {
                'date': f'{start_year}:{end_year}',
                'format': 'json',
                'per_page': 1000
            }
            
            try:
                response = self._request_with_retry(url, params=params)
                data = response.json()
                
                if len(data) > 1:
                    for item in data[1]:
                        if item['value'] is not None:
                            records.append({
                                'country': country,
                                'year': int(item['date']),
                                'value': float(item['value'])
                            })
            except Exception as e:
                print(f"Error fetching {country}: {e}")
                continue
        
        df = pd.DataFrame(records)
        return df
    
    def _fetch_owid(
        self,
        indicator: str,
        countries: Optional[List[str]],
        start_year: int,
        end_year: int
    ) -> pd.DataFrame:
        """Fetch data from Our World in Data COVID dataset."""
        df_full = self._load_full_owid_dataset()
        
        if indicator not in df_full.columns:
            raise ValueError(
                f"Indicator '{indicator}' not found in OWID dataset. "
                f"Available columns include: {', '.join(df_full.columns[:20])}..."
            )
        
        df = df_full[['iso_code', 'date', indicator]].copy()
        df['date'] = pd.to_datetime(df['date'])
        df['year'] = df['date'].dt.year
        
        df = df[(df['year'] >= start_year) & (df['year'] <= end_year)]
        if countries is not None:
            df = df[df['iso_code'].isin(countries)]
        
        df = df.rename(columns={'iso_code': 'country', indicator: 'value'})
        df['value'] = pd.to_numeric(df['value'], errors='coerce')
        df = df.dropna(subset=['value'])
        
        # Aggregate daily values to yearly averages for stability
        df = df.groupby(['country', 'year'], as_index=False)['value'].mean()
        return df
    
    def _load_full_owid_dataset(self) -> pd.DataFrame:
        """Load (and cache) the OWID COVID dataset."""
        cache_path = self.cache_dir / "owid_covid_data.parquet"
        if cache_path.exists():
            return pd.read_parquet(cache_path)
        
        url = "https://covid.ourworldindata.org/data/owid-covid-data.csv"
        response = self._request_with_retry(url)
        df_full = pd.read_csv(io.BytesIO(response.content))
        df_full.to_parquet(cache_path)
        return df_full


class HealthDataPreprocessor:
    """Preprocessing and normalization for health time series."""
    
    @staticmethod
    def normalize_indicator(
        df: pd.DataFrame,
        method: str = 'minmax',
        target_range: Tuple[float, float] = (0.0, 1.0)
    ) -> pd.DataFrame:
        """
        Normalize indicator values.
        
        Args:
            df: DataFrame with 'value' column
            method: 'minmax', 'zscore', or 'log_minmax'
            target_range: Target range for minmax normalization
            
        Returns:
            DataFrame with additional 'value_normalized' column
        """
        df = df.copy()
        
        if method == 'minmax':
            vmin, vmax = df['value'].min(), df['value'].max()
            df['value_normalized'] = (df['value'] - vmin) / (vmax - vmin)
            df['value_normalized'] = (
                df['value_normalized'] * (target_range[1] - target_range[0]) + target_range[0]
            )
        
        elif method == 'zscore':
            mean, std = df['value'].mean(), df['value'].std()
            df['value_normalized'] = (df['value'] - mean) / std
        
        elif method == 'log_minmax':
            df['value_log'] = np.log1p(df['value'])
            vmin, vmax = df['value_log'].min(), df['value_log'].max()
            df['value_normalized'] = (df['value_log'] - vmin) / (vmax - vmin)
            df['value_normalized'] = (
                df['value_normalized'] * (target_range[1] - target_range[0]) + target_range[0]
            )
        
        return df
    
    @staticmethod
    def interpolate_time_series(
        df: pd.DataFrame,
        country: str,
        target_resolution: str = 'yearly',
        micro_steps: int = 50
    ) -> np.ndarray:
        """
        Interpolate time series to target resolution with micro-steps.
        
        Args:
            df: DataFrame filtered for single country
            country: Country code
            target_resolution: 'yearly', 'monthly', etc.
            micro_steps: Number of micro-steps between macro-steps
            
        Returns:
            Array of shape (T * micro_steps,) with interpolated values
        """
        country_df = df[df['country'] == country].sort_values('year')
        years = country_df['year'].values
        values = country_df['value_normalized'].values
        
        # Create dense yearly grid
        year_min, year_max = years.min(), years.max()
        dense_years = np.arange(year_min, year_max + 1)
        
        # Interpolate missing years
        dense_values = np.interp(dense_years, years, values)
        
        # Create micro-step interpolation
        T = len(dense_values)
        micro_array = np.zeros(T * micro_steps)
        
        for i in range(T):
            start_val = dense_values[i]
            end_val = dense_values[i + 1] if i < T - 1 else start_val
            
            for k in range(micro_steps):
                alpha = k / micro_steps
                micro_array[i * micro_steps + k] = (1 - alpha) * start_val + alpha * end_val
        
        return micro_array
    
    @staticmethod
    def get_top_burden_countries(
        df: pd.DataFrame,
        n: int = 50,
        year: int = 2019
    ) -> List[str]:
        """
        Get top N countries by indicator value in a given year.
        
        Args:
            df: DataFrame with health data
            n: Number of countries to return
            year: Reference year for ranking
            
        Returns:
            List of country codes
        """
        year_df = df[df['year'] == year].copy()
        year_df = year_df.nlargest(n, 'value')
        return year_df['country'].tolist()


# Example usage and testing
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Download health indicator data')
    parser.add_argument('--indicators', nargs='+', default=['TB_INCIDENCE'])
    parser.add_argument('--source', choices=['WHO_GHO', 'WORLD_BANK', 'OWID'], default='WHO_GHO')
    parser.add_argument('--countries', type=int, default=50, help='Top N countries to keep')
    parser.add_argument('--country-codes', nargs='*', help='Specific ISO3 country codes (overrides --countries)')
    parser.add_argument('--start_year', type=int, default=1990)
    parser.add_argument('--end_year', type=int, default=2020)
    parser.add_argument('--normalization', choices=['minmax', 'zscore', 'log_minmax'], default='minmax')
    parser.add_argument('--cache-dir', default='./data/cache', help='Directory for cached downloads')
    parser.add_argument('--micro-steps', type=int, default=50, help='Micro-steps per macro-step for interpolation preview')
    args = parser.parse_args()
    
    loader = HealthDataLoader(cache_dir=args.cache_dir)
    preprocessor = HealthDataPreprocessor()
    
    for indicator in args.indicators:
        print(f"\n{'='*60}")
        print(f"Processing {indicator} ({args.source})")
        print('='*60)
        
        df = loader.load_indicator(
            indicator=indicator,
            source=args.source,
            countries=args.country_codes,
            start_year=args.start_year,
            end_year=args.end_year
        )
        
        if df.empty:
            print("No records returned for the requested configuration.")
            continue
        
        print(f"Loaded {len(df)} records")
        print(f"Countries: {df['country'].nunique()}")
        print(f"Year range: {df['year'].min()} - {df['year'].max()}")
        
        df_norm = preprocessor.normalize_indicator(df, method=args.normalization)
        selected_countries = args.country_codes or preprocessor.get_top_burden_countries(df_norm, n=args.countries)
        print(f"Selected countries ({len(selected_countries)}): {selected_countries[:10]}...")
        
        if selected_countries:
            example_country = selected_countries[0]
            micro_series = preprocessor.interpolate_time_series(
                df_norm[df_norm['country'].isin(selected_countries)],
                example_country,
                micro_steps=args.micro_steps
            )
            print(f"Interpolated series for {example_country}: {micro_series.shape}")
