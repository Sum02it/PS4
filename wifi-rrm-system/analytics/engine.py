"""
Analytics engine for WiFi RRM monitoring system.

Orchestrates data pipeline processing, real-time analytics, and comprehensive
reporting with performance optimization and caching capabilities.
"""

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Callable
from datetime import datetime, timedelta
from collections import deque
import logging

from .metrics import MetricsEngine
from ..models.events import Event, AcceptanceEvent, DiagnosticEvent, NeighborReportEvent
from ..models.neighbor import NeighborReport, NeighborRanking, RankingAlgorithm
from ..models.identity import ClientIdentity, DeviceIdentity
from ..config.settings import Settings


@dataclass
class ProcessingBatch:
    """Batch of events for processing."""

    batch_id: str
    events: List[Event] = field(default_factory=list)
    start_time: datetime = field(default_factory=datetime.now)
    processing_start: Optional[datetime] = None
    processing_end: Optional[datetime] = None
    status: str = "pending"

    @property
    def processing_time_ms(self) -> Optional[float]:
        """Calculate processing time in milliseconds."""
        if self.processing_start and self.processing_end:
            return (self.processing_end - self.processing_start).total_seconds() * 1000
        return None

    @property
    def batch_size(self) -> int:
        """Get batch size."""
        return len(self.events)


@dataclass
class CacheEntry:
    """Cache entry with TTL support."""

    data: Any
    timestamp: datetime = field(default_factory=datetime.now)
    ttl_seconds: int = 300  # 5 minutes default

    @property
    def is_expired(self) -> bool:
        """Check if cache entry has expired."""
        return (datetime.now() - self.timestamp).total_seconds() > self.ttl_seconds


class DataPipeline:
    """Data processing pipeline for events."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.event_queue: deque = deque()
        self.processing_batches: Dict[str, ProcessingBatch] = {}
        self.batch_counter = 0

        # Batch processing settings
        self.batch_size_limit = settings.data.batch_size
        self.batch_time_window = settings.batch_window_seconds

        # Performance tracking
        self.processing_times: deque = deque(maxlen=1000)  # Last 1000 processing times
        self.throughput_history: deque = deque(maxlen=100)  # Last 100 throughput measurements

    def enqueue_events(self, events: List[Event]) -> None:
        """Add events to processing queue."""
        self.event_queue.extend(events)

    def enqueue_event(self, event: Event) -> None:
        """Add single event to processing queue."""
        self.event_queue.append(event)

    def get_next_batch(self) -> Optional[ProcessingBatch]:
        """Get next batch of events for processing."""
        if not self.event_queue:
            return None

        # Check if we should create a batch based on size or time
        batch_events = []
        start_time = datetime.now()

        # Collect events up to batch size limit
        while len(batch_events) < self.batch_size_limit and self.event_queue:
            event = self.event_queue.popleft()

            # Skip expired events
            if event.is_expired:
                continue

            batch_events.append(event)

            # Check if we've exceeded the time window from first event
            if len(batch_events) == 1:
                start_time = event.timestamp

            time_since_first = (datetime.now() - start_time).total_seconds()
            if time_since_first >= self.batch_time_window:
                break

        if not batch_events:
            return None

        self.batch_counter += 1
        batch = ProcessingBatch(
            batch_id=f"batch_{self.batch_counter}",
            events=batch_events,
            start_time=start_time
        )

        self.processing_batches[batch.batch_id] = batch
        return batch

    def complete_batch(self, batch: ProcessingBatch, success: bool = True) -> None:
        """Mark batch as completed."""
        batch.processing_end = datetime.now()
        batch.status = "completed" if success else "failed"

        if batch.processing_time_ms:
            self.processing_times.append(batch.processing_time_ms)
            self._update_throughput()

    def _update_throughput(self) -> None:
        """Update throughput measurements."""
        if len(self.processing_times) >= 10:  # Need minimum data points
            recent_times = list(self.processing_times)[-10:]

            # Calculate events per second
            total_events = sum(len(batch.events) for batch in list(self.processing_batches.values())[-10:])
            total_time_ms = sum(recent_times)

            if total_time_ms > 0:
                throughput = (total_events / total_time_ms) * 1000  # events/second
                self.throughput_history.append(throughput)

    @property
    def avg_processing_time_ms(self) -> Optional[float]:
        """Get average processing time."""
        return sum(self.processing_times) / len(self.processing_times) if self.processing_times else None

    @property
    def avg_throughput_events_per_sec(self) -> Optional[float]:
        """Get average throughput."""
        return sum(self.throughput_history) / len(self.throughput_history) if self.throughput_history else None

    def get_pipeline_stats(self) -> Dict[str, Any]:
        """Get pipeline performance statistics."""
        return {
            'queue_length': len(self.event_queue),
            'active_batches': len([b for b in self.processing_batches.values() if b.status == "pending"]),
            'completed_batches': len([b for b in self.processing_batches.values() if b.status == "completed"]),
            'failed_batches': len([b for b in self.processing_batches.values() if b.status == "failed"]),
            'avg_processing_time_ms': self.avg_processing_time_ms,
            'avg_throughput_eps': self.avg_throughput_events_per_sec
        }


class AnalyticsEngine:
    """Main analytics engine coordinating all subsystems."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.logger = logging.getLogger(__name__)

        # Core components
        self.metrics_engine = MetricsEngine()
        self.data_pipeline = DataPipeline(settings)

        # Caching system
        self.result_cache: Dict[str, CacheEntry] = {}
        self.cache_enabled = settings.viz.enable_caching
        self.max_cache_size = settings.viz.max_cache_size_mb * 1024 * 1024  # MB to bytes
        self.current_cache_size = 0

        # Threading and concurrency
        self.executor = ThreadPoolExecutor(max_workers=settings.data.max_workers)
        self.processing_thread: Optional[threading.Thread] = None
        self.stop_processing = threading.Event()

        # Real-time processing
        self.real_time_enabled = settings.monitoring_enabled
        self.collection_interval = settings.collection_interval_seconds

        # Callbacks
        self.event_processors: Dict[str, Callable] = {}
        self.alert_callbacks: List[Callable] = []

        # Performance monitoring
        self.last_health_check = datetime.now()
        self.health_check_interval = 60  # seconds

        self._register_default_processors()

    def _register_default_processors(self):
        """Register default event processors."""
        self.event_processors.update({
            'acceptance': self._process_acceptance_event,
            'diagnostic': self._process_diagnostic_event,
            'neighbor_report': self._process_neighbor_report_event
        })

    def _process_acceptance_event(self, event: AcceptanceEvent) -> None:
        """Process acceptance event."""
        self.metrics_engine.process_acceptance_event(event)

        # Update device tracking if needed
        if hasattr(event, 'client_device') and event.client_device:
            # Could integrate with device identity management here
            pass

    def _process_diagnostic_event(self, event: DiagnosticEvent) -> None:
        """Process diagnostic event."""
        self.metrics_engine.process_diagnostic_event(event)

        # Check for issues that need immediate attention
        if event.needs_optimization:
            alert = {
                'type': 'diagnostic_issue',
                'severity': 'medium',
                'message': f'Performance optimization needed for client {event.target_device}',
                'device': event.target_device,
                'ap': event.source_ap,
                'quality_score': event.connection_quality_score
            }
            self._trigger_alerts([alert])

    def _process_neighbor_report_event(self, event: NeighborReportEvent) -> None:
        """Process neighbor report event."""
        # This would integrate with neighbor ranking algorithms
        # For now, just store the report for analysis

        cache_key = f"neighbor_report_{event.reporting_ap}_{event.target_device}"
        self._cache_result(cache_key, event.to_dict(), ttl_seconds=600)  # 10 minutes

    def process_events(self, events: List[Event]) -> Dict[str, Any]:
        """Process batch of events through the analytics pipeline."""
        start_time = datetime.now()

        # Enqueue events for batch processing
        self.data_pipeline.enqueue_events(events)

        if self.real_time_enabled:
            # Process in real-time
            return self._process_realtime_batch()
        else:
            # Batch processing mode
            return self._process_batch_mode()

    def _process_realtime_batch(self) -> Dict[str, Any]:
        """Process events in real-time mode."""
        results = {'processed': 0, 'errors': 0, 'warnings': 0}

        try:
            while True:
                batch = self.data_pipeline.get_next_batch()
                if not batch:
                    break

                batch.processing_start = datetime.now()

                # Process batch
                batch_results = self._process_batch(batch)
                results['processed'] += batch_results.get('processed', 0)
                results['errors'] += batch_results.get('errors', 0)
                results['warnings'] += batch_results.get('warnings', 0)

                batch.processing_end = datetime.now()
                self.data_pipeline.complete_batch(batch, results['errors'] == 0)

        except Exception as e:
            self.logger.error(f"Batch processing error: {e}")
            results['errors'] += 1

        return results

    def _process_batch_mode(self) -> Dict[str, Any]:
        """Process events in batch mode."""
        batch = self.data_pipeline.get_next_batch()
        if not batch:
            return {'processed': 0, 'errors': 0, 'warnings': 0}

        batch.processing_start = datetime.now()
        results = self._process_batch(batch)
        batch.processing_end = datetime.now()

        self.data_pipeline.complete_batch(batch, results.get('errors', 0) == 0)
        return results

    def _process_batch(self, batch: ProcessingBatch) -> Dict[str, Any]:
        """Process a single batch of events."""
        results = {'processed': 0, 'errors': 0, 'warnings': 0}

        # Group events by type for efficient processing
        events_by_type = {}
        for event in batch.events:
            event_type = event.event_type.value
            if event_type not in events_by_type:
                events_by_type[event_type] = []
            events_by_type[event_type].append(event)

        # Process each event type
        for event_type, type_events in events_by_type.items():
            processor = self.event_processors.get(event_type)
            if processor:
                futures = []

                # Submit events for concurrent processing
                for event in type_events:
                    future = self.executor.submit(self._safe_process_event, processor, event)
                    futures.append(future)

                # Collect results
                for future in as_completed(futures):
                    result = future.result()
                    results['processed'] += result.get('processed', 0)
                    results['errors'] += result.get('errors', 0)
                    results['warnings'] += result.get('warnings', 0)
            else:
                self.logger.warning(f"No processor found for event type: {event_type}")
                results['warnings'] += len(type_events)

        return results

    def _safe_process_event(self, processor: Callable, event: Event) -> Dict[str, int]:
        """Safely process a single event with error handling."""
        try:
            processor(event)
            return {'processed': 1, 'errors': 0, 'warnings': 0}
        except Exception as e:
            self.logger.error(f"Event processing error: {e}")
            return {'processed': 0, 'errors': 1, 'warnings': 0}

    def rank_neighbors(self, neighbor_report: NeighborReport,
                      algorithms: List[RankingAlgorithm] = None) -> NeighborRanking:
        """Rank neighbors using specified algorithms."""
        if algorithms is None:
            algorithms = [RankingAlgorithm.MULTI_METRIC]

        rankings = NeighborRanking(algorithm_used=algorithms[0])

        # Run ranking algorithms
        neighbors = neighbor_report.neighbors

        if not neighbors:
            return rankings

        # Simple RSSI ranking
        if RankingAlgorithm.RSSI_ONLY in algorithms:
            rssi_ranking = NeighborRanking.rank_by_rssi_only(neighbors)
            rankings.rankings.update(rssi_ranking.rankings)

        # RSSI + Load balancing
        if RankingAlgorithm.RSSI_LOAD_BALANCED in algorithms:
            load_ranking = NeighborRanking.rank_by_rssi_load_balanced(neighbors)
            rankings.rankings.update(load_ranking.rankings)

        # Multi-metric ranking (default)
        if RankingAlgorithm.MULTI_METRIC in algorithms:
            multi_ranking = NeighborRanking.rank_by_multi_metric(neighbors)
            rankings.rankings.update(multi_ranking.rankings)
            rankings.algorithm_used = RankingAlgorithm.MULTI_METRIC

        return rankings

    def get_acceptance_analytics(self, cache: bool = True) -> Dict[str, Any]:
        """Get comprehensive acceptance analytics."""
        cache_key = "acceptance_analytics"

        if cache and self.cache_enabled:
            cached = self._get_cached_result(cache_key)
            if cached:
                return cached

        report = self.metrics_engine.get_acceptance_report()

        if cache and self.cache_enabled:
            self._cache_result(cache_key, report, ttl_seconds=300)  # 5 minutes

        return report

    def get_diagnostic_analytics(self, cache: bool = True) -> Dict[str, Any]:
        """Get comprehensive diagnostic analytics."""
        cache_key = "diagnostic_analytics"

        if cache and self.cache_enabled:
            cached = self._get_cached_result(cache_key)
            if cached:
                return cached

        report = self.metrics_engine.get_diagnostic_report()

        if cache and self.cache_enabled:
            self._cache_result(cache_key, report, ttl_seconds=300)

        return report

    def get_success_matrix_analytics(self, cache: bool = True) -> Dict[str, Any]:
        """Get success matrix analytics."""
        cache_key = "success_matrix_analytics"

        if cache and self.cache_enabled:
            cached = self._get_cached_result(cache_key)
            if cached:
                return cached

        report = self.metrics_engine.get_success_matrix_report()

        if cache and self.cache_enabled:
            self._cache_result(cache_key, report, ttl_seconds=600)  # 10 minutes

        return report

    def get_system_health_score(self) -> float:
        """Get overall system health score."""
        return self.metrics_engine.get_health_score()

    def get_system_alerts(self) -> List[Dict[str, Any]]:
        """Get current system alerts."""
        alerts = self.metrics_engine.get_alerts()

        # Add pipeline alerts
        pipeline_stats = self.data_pipeline.get_pipeline_stats()
        if pipeline_stats.get('queue_length', 0) > 1000:
            alerts.append({
                'type': 'pipeline_backlog',
                'severity': 'high',
                'message': f'Event queue backlog: {pipeline_stats["queue_length"]} events',
                'current_value': pipeline_stats['queue_length'],
                'threshold': 1000
            })

        # Trigger alert callbacks
        if alerts:
            self._trigger_alerts(alerts)

        return alerts

    def get_performance_metrics(self) -> Dict[str, Any]:
        """Get analytics engine performance metrics."""
        return {
            'pipeline_stats': self.data_pipeline.get_pipeline_stats(),
            'cache_stats': self._get_cache_stats(),
            'thread_stats': {
                'active_threads': len(self.executor._threads),
                'max_workers': self.settings.data.max_workers,
                'queue_size': self.executor._work_queue.qsize() if hasattr(self.executor._work_queue, 'qsize') else 0
            },
            'uptime_seconds': (datetime.now() - self.last_health_check).total_seconds()
        }

    def _get_cache_stats(self) -> Dict[str, Any]:
        """Get cache performance statistics."""
        if not self.cache_enabled:
            return {'enabled': False}

        total_entries = len(self.result_cache)
        expired_entries = sum(1 for entry in self.result_cache.values() if entry.is_expired)
        hit_rate = 0.0  # Would need to track hits/misses to calculate

        return {
            'enabled': True,
            'total_entries': total_entries,
            'expired_entries': expired_entries,
            'current_size_mb': self.current_cache_size / (1024 * 1024),
            'max_size_mb': self.max_cache_size / (1024 * 1024),
            'hit_rate': hit_rate
        }

    def _cache_result(self, key: str, data: Any, ttl_seconds: int = 300) -> None:
        """Cache a result with TTL."""
        if not self.cache_enabled:
            return

        # Clean expired entries first
        self._cleanup_expired_cache()

        entry = CacheEntry(data=data, ttl_seconds=ttl_seconds)

        # Remove old entry if exists
        if key in self.result_cache:
            old_entry = self.result_cache[key]
            self.current_cache_size -= self._estimate_size(old_entry.data)

        # Check cache size limit
        if self.current_cache_size >= self.max_cache_size:
            self._evict_cache_entries()

        # Add new entry
        self.result_cache[key] = entry
        self.current_cache_size += self._estimate_size(data)

    def _get_cached_result(self, key: str) -> Optional[Any]:
        """Retrieve cached result if valid."""
        if not self.cache_enabled or key not in self.result_cache:
            return None

        entry = self.result_cache[key]
        if entry.is_expired:
            del self.result_cache[key]
            self.current_cache_size -= self._estimate_size(entry.data)
            return None

        return entry.data

    def _cleanup_expired_cache(self) -> None:
        """Remove expired cache entries."""
        expired_keys = [k for k, v in self.result_cache.items() if v.is_expired]

        for key in expired_keys:
            entry = self.result_cache[key]
            self.current_cache_size -= self._estimate_size(entry.data)
            del self.result_cache[key]

    def _evict_cache_entries(self) -> None:
        """Evict cache entries using LRU policy."""
        # Simple eviction: remove oldest entries until under limit
        entries_by_age = sorted(
            self.result_cache.items(),
            key=lambda x: x[1].timestamp
        )

        for key, entry in entries_by_age:
            self.current_cache_size -= self._estimate_size(entry.data)
            del self.result_cache[key]

            if self.current_cache_size < self.max_cache_size * 0.8:  # Leave 20% free
                break

    def _estimate_size(self, data: Any) -> int:
        """Estimate memory size of data structure."""
        # Rough estimation
        try:
            if isinstance(data, dict):
                size = sum(self._estimate_size(v) for v in data.values())
                size += len(data) * 32  # Dictionary overhead
            elif isinstance(data, list):
                size = sum(self._estimate_size(item) for item in data)
            elif isinstance(data, str):
                size = len(data) * 2  # UTF-8 chars
            elif isinstance(data, (int, float)):
                size = 28 if isinstance(data, int) else 24
            else:
                size = 32  # Default object size
            return size
        except:
            return 32  # Safe default

    def _trigger_alerts(self, alerts: List[Dict[str, Any]]) -> None:
        """Trigger alert callbacks."""
        for callback in self.alert_callbacks:
            try:
                callback(alerts)
            except Exception as e:
                self.logger.error(f"Alert callback error: {e}")

    def add_alert_callback(self, callback: Callable) -> None:
        """Add alert callback function."""
        self.alert_callbacks.append(callback)

    def add_event_processor(self, event_type: str, processor: Callable) -> None:
        """Add custom event processor."""
        self.event_processors[event_type] = processor

    def start_realtime_processing(self) -> None:
        """Start real-time event processing loop."""
        if self.processing_thread and self.processing_thread.is_alive():
            return

        self.stop_processing.clear()
        self.processing_thread = threading.Thread(target=self._realtime_loop, daemon=True)
        self.processing_thread.start()

    def stop_realtime_processing(self) -> None:
        """Stop real-time processing."""
        self.stop_processing.set()
        if self.processing_thread:
            self.processing_thread.join(timeout=5)

    def _realtime_loop(self) -> None:
        """Real-time processing loop."""
        while not self.stop_processing.is_set():
            try:
                time.sleep(self.collection_interval)

                # Health check
                if (datetime.now() - self.last_health_check).total_seconds() > self.health_check_interval:
                    self._perform_health_check()
                    self.last_health_check = datetime.now()

            except Exception as e:
                self.logger.error(f"Realtime loop error: {e}")

    def _perform_health_check(self) -> None:
        """Perform system health check."""
        health_score = self.get_system_health_score()
        alerts = self.get_system_alerts()

        if health_score < 0.5 or len(alerts) > 0:
            self.logger.warning(f"Health check: score={health_score:.2f}, alerts={len(alerts)}")

        # Could trigger escalation procedures here for low health scores

    def shutdown(self) -> None:
        """Graceful shutdown of analytics engine."""
        self.logger.info("Shutting down analytics engine...")

        self.stop_realtime_processing()

        if not self.executor._shutdown:
            self.executor.shutdown(wait=True)

        self.logger.info("Analytics engine shutdown complete.")
