"""Tests for data validation utilities."""

import unittest
from utils.validation import DataValidator

class TestValidation(unittest.TestCase):

    def test_rssi_validation(self):
        """Test RSSI range validation."""
        validator = DataValidator()
        # Test valid RSSI
        self.assertTrue(validator.validate_rssi(-50))
        # Test invalid RSSI
        self.assertFalse(validator.validate_rssi(-150))

if __name__ == '__main__':
