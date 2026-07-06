"""
Core data models for WiFi RRM monitoring system.

Provides type-safe data structures for device identity, events, and 802.11k neighbor reports.
"""

from .identity import DeviceIdentity, ClientIdentity
from .events import Event, AcceptanceEvent, NeighborReportEvent, DiagnosticEvent
from .neighbor import NeighborReport, NeighborRanking, APNeighbor

__all__ = [
    'DeviceIdentity', 'ClientIdentity',
    'Event', 'AcceptanceEvent', 'NeighborReportEvent', 'DiagnosticEvent',
    'NeighborReport', 'NeighborRanking', 'APNeighbor'
]
