"""
Helper utilities for WiFi RRM monitoring system.

Provides data processing, statistical utilities, logging helpers,
and general-purpose functions for the complete system.
"""

import logging
import json
import csv
from pathlib import Path
from typing import Dict, List, Optional, Any, Union, Tuple, Iterable
from datetime import datetime, timedelta
from collections import defaultdict, Counter
import statistics
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
import gzip

from ..config.settings import Settings


class DataProcessor:
    """
    Data processing utilities for WiFi RRM data.

    Handles file I/O, data conversion, filtering, and batch processing operations.
    """

    SUPPORTED_FORMATS = ['json', 'csv', 'jsonl', 'parquet', 'gzip', 'txt']

    def __init__(self, settings: Settings):
        self.settings = settings
        self.data_dir = Path(settings.data.data_dir)
        self.cache_dir = Path(settings.data.cache_dir)
        self.output_dir = Path(settings.data.output_dir)

        # Create directories if they don't exist
        for directory in [self.data_dir, self.cache_dir, self.output_dir]:
            directory.mkdir(parents=True, exist_ok=True)

    def save_data(self, data: Any, filename: str,
                 format: str = None, compression: str = None) -> str:
        """
        Save data to file in specified format.

        Args:
            data: Data to save (dict, list, DataFrame, etc.)
            filename: Output filename (without extension)
            format: Output format ('json', 'csv', 'jsonl', 'parquet')
            compression: Compression method ('gzip', etc.)

        Returns:
            Path to saved file
        """
        if format is None:
            format = 'json'
        if compression is None and self.settings.data.compression:
            compression = self.settings.data.compression

        filepath = self._get_filepath(filename, format, compression)

        try:
            if format == 'json':
                self._save_json(data, filepath, compression)
            elif format == 'csv':
                self._save_csv(data, filepath, compression)
            elif format == 'jsonl':
                self._save_jsonl(data, filepath, compression)
            elif format == 'parquet':
                self._save_parquet(data, filepath)
            else:
                raise ValueError(f"Unsupported format: {format}")

        except Exception as e:
            raise IOError(f"Failed to save data to {filepath}: {e}")

        return str(filepath)

    def load_data(self, filename: str, format: str = None) -> Any:
        """
        Load data from file.

        Args:
            filename: Input filename
            format: Input format (auto-detected if not specified)

        Returns:
            Loaded data
        """
        filepath = Path(filename)

        if not filepath.exists():
            # Try adding data directory
            filepath = self.data_dir / filename

        if not filepath.exists():
            raise FileNotFoundError(f"File not found: {filename}")

        if format is None:
            format = filepath.suffix.lstrip('.')

        try:
            if format == 'json':
                return self._load_json(filepath)
            elif format == 'csv':
                return self._load_csv(filepath)
            elif format == 'jsonl':
                return self._load_jsonl(filepath)
            elif format == 'parquet':
                return self._load_parquet(filepath)
            else:
                raise ValueError(f"Unsupported format: {format}")

        except Exception as e:
            raise IOError(f"Failed to load data from {filepath}: {e}")

    def filter_data(self, data: Union[List, pd.DataFrame],
                   filters: Dict[str, Any]) -> Union[List, pd.DataFrame]:
        """
        Filter data based on criteria.

        Args:
            data: Input data
            filters: Dictionary of field -> value filters

        Returns:
            Filtered data
        """
        if isinstance(data, pd.DataFrame):
            mask = pd.Series([True] * len(data), index=data.index)

            for field, criteria in filters.items():
                if field not in data.columns:
                    continue

                if isinstance(criteria, dict):
                    # Range filter: {'min': x, 'max': y}
                    if 'min' in criteria:
                        mask &= data[field] >= criteria['min']
                    if 'max' in criteria:
                        mask &= data[field] <= criteria['max']
                elif isinstance(criteria, list):
                    # List filter: field in list
                    mask &= data[field].isin(criteria)
                else:
                    # Exact match
                    mask &= data[field] == criteria

            return data[mask]

        elif isinstance(data, list):
            filtered = []
            for item in data:
                if isinstance(item, dict):
                    match = True
                    for field, criteria in filters.items():
                        if field not in item:
                            match = False
                            break

                        value = item[field]
                        if isinstance(criteria, dict):
                            if 'min' in criteria and value < criteria['min']:
                                match = False
                                break
                            if 'max' in criteria and value > criteria['max']:
                                match = False
                                break
                        elif isinstance(criteria, list):
                            if value not in criteria:
                                match = False
                                break
                        elif value != criteria:
                            match = False
                            break

                    if match:
                        filtered.append(item)

            return filtered

        else:
            raise TypeError("Data must be list or DataFrame")

    def aggregate_data(self, data: Union[List, pd.DataFrame],
                      group_by: Union[str, List[str]],
                      aggregations: Dict[str, str]) -> pd.DataFrame:
        """
        Aggregate data by fields with specified operations.

        Args:
            data: Input data
            group_by: Field(s) to group by
            aggregations: Field -> aggregation_function mappings

        Returns:
            Aggregated DataFrame
        """
        df = pd.DataFrame(data) if not isinstance(data, pd.DataFrame) else data

        # Map string aggregation names to functions
        agg_funcs = {
            'count': 'count',
            'sum': 'sum',
            'mean': 'mean',
            'median': 'median',
            'min': 'min',
            'max': 'max',
            'std': 'std',
            'var': 'var'
        }

        # Convert string functions to actual functions
        numeric_aggs = {}
        for field, func in aggregations.items():
            if callable(func):
                numeric_aggs[field] = func
            else:
                numeric_aggs[field] = agg_funcs.get(func, 'mean')

        return df.groupby(group_by).agg(numeric_aggs).reset_index()

    def batch_process(self, data_items: List[Any],
                     process_func: callable,
                     batch_size: int = None,
                     max_workers: int = None) -> List[Any]:
        """
        Process data items in batches using threading.

        Args:
            data_items: Items to process
            process_func: Function to apply to each item
            batch_size: Size of each batch
            max_workers: Maximum worker threads

        Returns:
            List of processed results
        """
        if batch_size is None:
            batch_size = self.settings.data.batch_size
        if max_workers is None:
            max_workers = self.settings.data.max_workers

        if len(data_items) <= batch_size:
            # Single batch
            return [process_func(item) for item in data_items]

        # Multi-batch processing
        results = []

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Process in batches
            for i in range(0, len(data_items), batch_size):
                batch = data_items[i:i + batch_size]
                batch_results = list(executor.map(process_func, batch))
                results.extend(batch_results)

        return results

    def _get_filepath(self, filename: str, format: str, compression: str = None) -> Path:
        """Generate proper filepath."""
        if compression == 'gzip':
            return self.output_dir / f"{filename}.{format}.gz"
        else:
            return self.output_dir / f"{filename}.{format}"

    def _save_json(self, data: Any, filepath: Path, compression: str = None) -> None:
        """Save data as JSON."""
        if compression == 'gzip':
            with gzip.open(filepath, 'wt', encoding='utf-8') as f:
                json.dump(data, f, indent=2, default=str)
        else:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, default=str)

    def _load_json(self, filepath: Path) -> Any:
        """Load data from JSON file."""
        if str(filepath).endswith('.gz'):
            with gzip.open(filepath, 'rt', encoding='utf-8') as f:
                return json.load(f)
        else:
            with open(filepath, 'r', encoding='utf-8') as f:
                return json.load(f)

    def _save_csv(self, data: Union[List[Dict], pd.DataFrame],
                 filepath: Path, compression: str = None) -> None:
        """Save data as CSV."""
        df = pd.DataFrame(data) if not isinstance(data, pd.DataFrame) else data

        if compression == 'gzip':
            df.to_csv(filepath, index=False, compression='gzip')
        else:
            df.to_csv(filepath, index=False)

    def _load_csv(self, filepath: Path) -> pd.DataFrame:
        """Load data from CSV file."""
        return pd.read_csv(filepath)

    def _save_jsonl(self, data: List[Dict], filepath: Path, compression: str = None) -> None:
        """Save data as JSON Lines."""
        if compression == 'gzip':
            with gzip.open(filepath, 'wt', encoding='utf-8') as f:
                for item in data:
                    json.dump(item, f, default=str)
                    f.write('\n')
        else:
            with open(filepath, 'w', encoding='utf-8') as f:
                for item in data:
                    json.dump(item, f, default=str)
                    f.write('\n')

    def _load_jsonl(self, filepath: Path) -> List[Dict]:
        """Load data from JSON Lines file."""
        data = []

        if str(filepath).endswith('.gz'):
            with gzip.open(filepath, 'rt', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        data.append(json.loads(line))
        else:
            with open(filepath, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        data.append(json.loads(line))

        return data

    def _save_parquet(self, data: Union[List[Dict], pd.DataFrame], filepath: Path) -> None:
        """Save data as Parquet."""
        df = pd.DataFrame(data) if not isinstance(data, pd.DataFrame) else data
        df.to_parquet(filepath)

    def _load_parquet(self, filepath: Path) -> pd.DataFrame:
        """Load data from Parquet file."""
        return pd.read_parquet(filepath)


class StatsHelper:
    """
    Statistical computation utilities.

    Provides advanced statistical functions beyond basic statistics module,
    with proper error handling and edge case management.
    """

    @staticmethod
    def calculate_percentiles(data: List[float], percentiles: List[float] = None) -> Dict[float, float]:
        """
        Calculate multiple percentiles of data.

        Args:
            data: Numeric data list
            percentiles: Percentile values (0-100)

        Returns:
            Dictionary mapping percentile -> value
        """
        if percentiles is None:
            percentiles = [25, 50, 75]  # Quartiles

        if not data:
            return {p: float('nan') for p in percentiles}

        sorted_data = sorted(data)
        n = len(sorted_data)

        results = {}
        for percentile in percentiles:
            if percentile < 0 or percentile > 100:
                results[percentile] = float('nan')
                continue

            # Calculate percentile position
            pos = (n - 1) * (percentile / 100)

            if pos.is_integer():
                results[percentile] = sorted_data[int(pos)]
            else:
                # Linear interpolation
                lower_idx = int(pos)
                upper_idx = lower_idx + 1

                if upper_idx >= n:
                    results[percentile] = sorted_data[lower_idx]
                else:
                    weight = pos - lower_idx
                    lower_val = sorted_data[lower_idx]
                    upper_val = sorted_data[upper_idx]
                    results[percentile] = lower_val + weight * (upper_val - lower_val)

        return results

    @staticmethod
    def calculate_wilson_confidence_interval(successes: int, total: int,
                                           confidence: float = 0.95) -> Tuple[float, float]:
        """
        Calculate Wilson confidence interval for proportion.

        More accurate than normal approximation for small samples or extreme proportions.

        Args:
            successes: Number of successes
            total: Total number of trials
            confidence: Confidence level (0.95 for 95% CI)

        Returns:
            (lower_bound, upper_bound)
        """
        if total == 0:
            return (0.0, 1.0)

        p_hat = successes / total
        z = {0.90: 1.645, 0.95: 1.96, 0.99: 2.576}.get(confidence, 1.96)

        # Wilson score interval formula
        denominator = 1 + z**2 / total
        center = (p_hat + z**2 / (2 * total)) / denominator
        spread = z * math.sqrt(p_hat * (1 - p_hat) / total + z**2 / (4 * total**2)) / denominator

        lower = max(0.0, center - spread)
        upper = min(1.0, center + spread)

        return (lower, upper)

    @staticmethod
    def calculate_cramers_v(observed: List[List[int]]) -> float:
        """
        Calculate Cramér's V for association between categorical variables.

        Measures strength of association on a scale from 0 to 1.

        Args:
            observed: Contingency table as list of lists

        Returns:
            Cramér's V statistic
        """
        if not observed or not observed[0]:
            return 0.0

        observed = np.array(observed)
        chi2 = np.sum((observed - np.outer(observed.sum(axis=0), observed.sum(axis=1)) /
                      observed.sum()) ** 2 / (np.outer(observed.sum(axis=0), observed.sum(axis=1)) /
                                             observed.sum()))

        n = observed.sum()
        phi_min = min(len(observed) - 1, len(observed[0]) - 1)

        if phi_min == 0:
            return 0.0

        return math.sqrt(chi2 / (n * phi_min))

    @staticmethod
    def calculate_moving_average(data: List[float], window_size: int) -> List[float]:
        """
        Calculate moving average of data.

        Args:
            data: Time series data
            window_size: Size of moving average window

        Returns:
            Moving average values
        """
        if window_size <= 0:
            raise ValueError("Window size must be positive")

        if len(data) < window_size:
            return [sum(data) / len(data)] * len(data)  # Simple average

        averages = []
        for i in range(len(data)):
            start_idx = max(0, i - window_size + 1)
            window = data[start_idx:i + 1]
            averages.append(sum(window) / len(window))

        return averages

    @staticmethod
    def detect_outliers_iqr(data: List[float], multiplier: float = 1.5) -> Tuple[List[int], List[float]]:
        """
        Detect outliers using IQR (Interquartile Range) method.

        Args:
            data: Numeric data
            multiplier: IQR multiplier (1.5 = standard, 3.0 = very conservative)

        Returns:
            (outlier_indices, outlier_values)
        """
        if len(data) < 4:
            return [], []

        sorted_data = sorted(data)
        q25, q75 = np.percentile(sorted_data, [25, 75])
        iqr = q75 - q25

        lower_bound = q25 - multiplier * iqr
        upper_bound = q75 + multiplier * iqr

        outliers = []
        outlier_indices = []

        for i, value in enumerate(data):
            if value < lower_bound or value > upper_bound:
                outliers.append(value)
                outlier_indices.append(i)

        return outlier_indices, outliers

    @staticmethod
    def calculate_autocorrelation(data: List[float], k: int) -> float:
        """
        Calculate autocorrelation of lag k.

        Measures linear dependence between values separated by k positions.

        Args:
            data: Time series data
            k: Lag for autocorrelation

        Returns:
            Autocorrelation coefficient (-1 to 1)
        """
        if len(data) <= k or k < 1:
            return 0.0

        # Calculate mean
        mean_val = sum(data) / len(data)

        # Calculate covariance at lag 0 and lag k
        cov_k = 0
        cov_0 = 0

        for i in range(len(data) - k):
            cov_k += (data[i] - mean_val) * (data[i + k] - mean_val)
            cov_0 += (data[i] - mean_val) ** 2

        if cov_0 == 0:
            return 0.0

        return cov_k / cov_0

    @staticmethod
    def calculate_entropy(data: List[Any]) -> float:
        """
        Calculate Shannon entropy of data.

        Measures uncertainty or randomness in the data.

        Args:
            data: Categorical data

        Returns:
            Shannon entropy (bits)
        """
        if not data:
            return 0.0

        # Count frequencies
        counts = Counter(data)
        n = len(data)

        entropy = 0.0
        for count in counts.values():
            probability = count / n
            entropy -= probability * math.log2(probability)

        return entropy

    @staticmethod
    def normalize_data(data: List[float],
                      method: str = 'zscore') -> Tuple[List[float], Dict[str, float]]:
        """
        Normalize data using various methods.

        Args:
            data: Numeric data to normalize
            method: Normalization method ('zscore', 'minmax', 'robust')

        Returns:
            (normalized_data, normalization_params)
        """
        if not data:
            return [], {}

        if method == 'zscore':
            mean_val = statistics.mean(data)
            std_val = statistics.stdev(data)
            if std_val == 0:
                normalized = [0.0] * len(data)
            else:
                normalized = [(x - mean_val) / std_val for x in data]

            params = {'mean': mean_val, 'std': std_val}

        elif method == 'minmax':
            min_val = min(data)
            max_val = max(data)
            range_val = max_val - min_val

            if range_val == 0:
                normalized = [0.0] * len(data)
            else:
                normalized = [(x - min_val) / range_val for x in data]

            params = {'min': min_val, 'max': max_val, 'range': range_val}

        elif method == 'robust':
            sorted_data = sorted(data)
            median_val = statistics.median(data)
            q25, q75 = np.percentile(data, [25, 75])
            iqr = q75 - q25

            if iqr == 0:
                normalized = [0.0] * len(data)
            else:
                normalized = [(x - median_val) / iqr for x in data]

            params = {'median': median_val, 'iqr': iqr, 'q25': q25, 'q75': q75}

        else:
            raise ValueError(f"Unknown normalization method: {method}")

        return normalized, params


class LoggingHelper:
    """
    Enhanced logging utilities with structured logging and performance tracking.

    Provides context-aware logging with timing, metrics, and structured output.
    """

    def __init__(self, logger_name: str = None):
        self.logger_name = logger_name or __name__
        self.performance_timers = {}
        self.setup_structured_logging()

    def setup_structured_logging(self) -> None:
        """Setup structured logging with JSON format."""
        self.logger = logging.getLogger(self.logger_name)

        # Only setup if not already configured
        if not self.logger.handlers:
            # Create JSON formatter
            log_format = json.dumps({
                "timestamp": "%(asctime)s",
                "level": "%(levelname)s",
                "logger": "%(name)s",
                "message": "%(message)s",
                "module": "%(module)s",
                "function": "%(funcName)s",
                "line": "%(lineno)d",
                "extra": "%(extra)s"
            }, default=str)

            # Remove JSON quotes and formatting
            log_format = log_format.replace('"', '').replace(',', ', ')

            formatter = logging.Formatter(log_format)

            # Console handler
            console_handler = logging.StreamHandler()
            console_handler.setFormatter(formatter)

            self.logger.addHandler(console_handler)
            self.logger.setLevel(logging.INFO)

    def start_timer(self, operation_name: str) -> str:
        """
        Start a performance timer.

        Args:
            operation_name: Name of the operation being timed

        Returns:
            Timer ID
        """
        timer_id = f"{operation_name}_{datetime.now().timestamp()}"
        self.performance_timers[timer_id] = datetime.now()

        self.logger.info(f"Started operation: {operation_name}",
                        extra={'operation': operation_name, 'event_type': 'timer_start'})

        return timer_id

    def end_timer(self, timer_id: str, additional_info: Dict[str, Any] = None) -> float:
        """
        End a performance timer and log the duration.

        Args:
            timer_id: Timer ID from start_timer
            additional_info: Additional logging information

        Returns:
            Elapsed time in seconds
        """
        if timer_id not in self.performance_timers:
            self.logger.warning(f"Timer not found: {timer_id}")
            return 0.0

        start_time = self.performance_timers[timer_id]
        end_time = datetime.now()
        elapsed = (end_time - start_time).total_seconds()

        del self.performance_timers[timer_id]

        operation_name = timer_id.split('_')[0]  # Extract operation name

        log_extra = {
            'operation': operation_name,
            'duration_seconds': elapsed,
            'event_type': 'timer_end'
        }

        if additional_info:
            log_extra.update(additional_info)

        self.logger.info(f"Completed {operation_name} in {elapsed:.3f}s",
                        extra=log_extra)

        return elapsed

    def log_metrics(self, metric_name: str, value: Union[float, int],
                   tags: Dict[str, Any] = None) -> None:
        """
        Log a metric with structured format.

        Args:
            metric_name: Name of the metric
            value: Metric value
            tags: Additional tags/metadata
        """
        log_extra = {
            'metric_name': metric_name,
            'metric_value': value,
            'event_type': 'metric'
        }

        if tags:
            log_extra.update(tags)

        self.logger.info(f"Metric: {metric_name} = {value}",
                        extra=log_extra)

    def log_error_with_context(self, error: Exception, context: Dict[str, Any] = None) -> None:
        """
        Log an error with additional context information.

        Args:
            error: Exception object
            context: Contextual information about the error
        """
        log_extra = {
            'error_type': type(error).__name__,
            'error_message': str(error),
            'event_type': 'error'
        }

        if context:
            log_extra.update(context)

        self.logger.error(f"Error: {error}", extra=log_extra)

    def log_performance_snapshot(self, component_name: str,
                               metrics: Dict[str, float]) -> None:
        """
        Log a performance snapshot for a component.

        Args:
            component_name: Name of the component
            metrics: Performance metrics dictionary
        """
        log_extra = {
            'component': component_name,
            'event_type': 'performance_snapshot',
            **metrics
        }

        metrics_str = ', '.join([f"{k}={v:.3f}" for k, v in metrics.items()])
        self.logger.info(f"Performance snapshot for {component_name}: {metrics_str}",
                        extra=log_extra)

    def create_child_logger(self, child_name: str) -> 'LoggingHelper':
        """
        Create a child logger with hierarchical names.

        Args:
            child_name: Name of the child logger

        Returns:
            New LoggingHelper instance
        """
        return LoggingHelper(f"{self.logger_name}.{child_name}")

    @staticmethod
    def setup_file_logging(filename: str, level: str = "INFO") -> None:
        """
        Setup file logging in addition to console logging.

        Args:
            filename: Log file path
            level: Logging level
        """
        logger = logging.getLogger()
        level_obj = getattr(logging, level.upper(), logging.INFO)

        file_handler = logging.FileHandler(filename)
        file_handler.setLevel(level_obj)

        # Use simple formatter for files
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(formatter)

        logger.addHandler(file_handler)

    def log_dataframe_stats(self, df_name: str, df: pd.DataFrame) -> None:
        """
        Log basic statistics about a DataFrame.

        Args:
            df_name: Name of the DataFrame
            df: DataFrame to analyze
        """
        if df.empty:
            self.logger.info(f"DataFrame '{df_name}' is empty")
            return

        stats = {
            'rows': len(df),
            'columns': len(df.columns),
            'memory_usage_mb': df.memory_usage(deep=True).sum() / (1024 * 1024),
            'numeric_columns': len(df.select_dtypes(include=[np.number]).columns),
            'object_columns': len(df.select_dtypes(include=['object']).columns),
            'null_values': df.isnull().sum().sum()
        }

        col_stats = {}
        for col in df.select_dtypes(include=[np.number]).columns[:5]:  # First 5 numeric columns
            col_stats[f"{col}_mean"] = df[col].mean()
            col_stats[f"{col}_std"] = df[col].std()
            col_stats[f"{col}_nulls"] = df[col].isnull().sum()

        stats.update(col_stats)

        self.log_performance_snapshot(f"dataframe_{df_name}", stats)


# Global default instances
default_stats_helper = StatsHelper()
default_logging_helper = LoggingHelper('wifi_rrm')
