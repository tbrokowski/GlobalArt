"""
Utilities for bundling processed health data artifacts.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


@dataclass
class DataModule:
    """
    Container for all intermediate artifacts produced by the data layer.
    
    Attributes:
        indicator: Indicator code (e.g., 'TB_INCIDENCE')
        data_source: Source identifier (WHO_GHO, WORLD_BANK, OWID)
        raw_df: Unmodified dataframe straight from the API
        normalized_df: Dataframe with `value_normalized` column
        time_series: Mapping country code -> interpolated numpy array
        country_codes: Ordered list of country codes used downstream
        country_id_map: Mapping country code -> integer ID
        country_embeddings: Optional lookup of country embeddings once created
        indicator_embedding: Optional indicator embedding vector
    """
    
    indicator: str
    data_source: str
    raw_df: pd.DataFrame
    normalized_df: pd.DataFrame
    time_series: Dict[str, np.ndarray]
    country_codes: List[str]
    country_id_map: Dict[str, int]
    country_embeddings: Optional[Dict[str, np.ndarray]] = None
    indicator_embedding: Optional[np.ndarray] = None
    metadata: Dict[str, str] = field(default_factory=dict)
    
    @property
    def num_countries(self) -> int:
        return len(self.country_codes)
    
    def attach_embeddings(
        self,
        country_embeddings: Dict[str, np.ndarray],
        indicator_embedding: np.ndarray
    ) -> None:
        """Store embedding lookups for later stages."""
        self.country_embeddings = country_embeddings
        self.indicator_embedding = indicator_embedding
    
    def require_embeddings(self) -> None:
        """Ensure embeddings are attached before downstream usage."""
        if self.country_embeddings is None or self.indicator_embedding is None:
            raise RuntimeError("Embeddings not attached to DataModule. Call attach_embeddings() first.")
    
    def summary(self) -> Dict[str, str]:
        """Return lightweight metadata for logging."""
        summary = {
            "indicator": self.indicator,
            "data_source": self.data_source,
            "num_countries": str(self.num_countries),
            "time_span": f"{int(self.normalized_df['year'].min())}-{int(self.normalized_df['year'].max())}",
        }
        summary.update(self.metadata)
        return summary


def build_data_module(
    config: Dict[str, Any],
    loader,
    preprocessor
) -> DataModule:
    """Utility to construct a DataModule from config, loader, and preprocessor."""
    data_config = config['data']
    raw_df = loader.load_indicator(
        indicator=data_config['indicator'],
        source=data_config['data_source'],
        start_year=data_config['time_range']['start_year'],
        end_year=data_config['time_range']['end_year']
    )
    
    normalized_df = preprocessor.normalize_indicator(
        raw_df,
        method=data_config['normalization'],
        target_range=tuple(data_config['target_range'])
    )
    
    top_countries = preprocessor.get_top_burden_countries(
        normalized_df,
        n=data_config['num_countries']
    )
    
    micro_steps = config['environment']['micro_steps_per_macro']
    time_series_dict: Dict[str, np.ndarray] = {}
    for country in top_countries:
        series = preprocessor.interpolate_time_series(
            normalized_df, country, micro_steps=micro_steps
        )
        time_series_dict[country] = series
    
    return DataModule(
        indicator=data_config['indicator'],
        data_source=data_config['data_source'],
        raw_df=raw_df,
        normalized_df=normalized_df,
        time_series=time_series_dict,
        country_codes=top_countries,
        country_id_map={code: idx for idx, code in enumerate(top_countries)},
        metadata={
            "normalization": data_config['normalization'],
            "target_range": str(data_config['target_range'])
        }
    )

