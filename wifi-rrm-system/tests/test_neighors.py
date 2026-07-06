"""Tests for neighbor ranking algorithms."""

import unittest
from models.neighbor import NeighborReport, APNeighbor, NeighborRanking, RankingAlgorithm

class TestNeighborRanking(unittest.TestCase):

    def test_neighbor_creation(self):
        """Test neighbor creation and properties."""
        neighbor = APNeighbor(bssid="AA:BB:CC:DD:EE:FF", channel=6, rssi_dbm=-45)
        self.assertEqual(neighbor.bssid, "AA:BB:CC:DD:EE:FF")
        self.assertEqual(neighbor.signal_strength_category, "good")

if __name__ == '__main__':
    unittest.main()
