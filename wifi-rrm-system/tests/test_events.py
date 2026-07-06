"""Unit tests for event models."""

import unittest
from datetime import datetime
from models.events import Event, AcceptanceEvent, DiagnosticEvent, AcceptanceStatus


class TestEventModels(unittest.TestCase):

    def test_event_creation(self):
        """Test basic event creation."""
        event = Event(event_type="test", source_device="test_device")
        self.assertEqual(event.source_device, "test_device")
        self.assertIsInstance(event.timestamp, datetime)

    def test_acceptance_event_success(self):
        """Test acceptance event success/failure."""
        event = AcceptanceEvent(
            source_device="AP_01",
            client_device="CLIENT_001",
            target_ap="AP_01"
        )

        event.mark_accepted()
        self.assertTrue(event.was_successful)
        self.assertEqual(event.status, AcceptanceStatus.ACCEPTED)

    def test_diagnostic_event_quality_score(self):
        """Test diagnostic event quality scoring."""
        event = DiagnosticEvent(
            source_device="AP_01",
            target_device="CLIENT_001",
            source_ap="AP_01"
        )

        event.rssi_dbm = -50
        event.snr_db = 25
        event.packet_loss_rate = 0.05

        score = event.connection_quality_score
        self.assertGreater(score, 0.0)
        self.assertLess(score, 1.0)


if __name__ == '__main__':
