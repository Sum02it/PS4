from collections import deque


class AirtimeMonitor:
    """
    Sliding window airtime budget monitor.
    Tracks sensing intervals and enforces utilization constraints.
    """
    def __init__(self, budget_pct=0.02, window_size_s=60.0):
        self.budget_pct = float(budget_pct)
        self.window_size = float(window_size_s)
        self.sensing_intervals = deque()  # (start_time, end_time, duration)
        self.total_sensing_time = 0.0
        self.total_blocked_time = 0.0

    def record_sensing(self, start_time, end_time):
        duration = max(0.0, float(end_time) - float(start_time))
        self.sensing_intervals.append((float(start_time), float(end_time), duration))
        self.total_sensing_time += duration
        current_time = float(end_time)
        # prune intervals outside window
        window_start = current_time - self.window_size
        while self.sensing_intervals and self.sensing_intervals[0][1] < window_start:
            self.sensing_intervals.popleft()

    def get_current_utilization(self, current_time=None):
        if not self.sensing_intervals:
            return 0.0
        if current_time is None:
            current_time = self.sensing_intervals[-1][1]
        current_time = float(current_time)
        window_start = current_time - self.window_size
        recent = sum(dur for s, e, dur in self.sensing_intervals if e >= window_start)
        return recent / self.window_size

    def is_over_budget(self, current_time=None):
        return self.get_current_utilization(current_time) > self.budget_pct

    def get_remaining_budget(self, current_time=None):
        utilized = self.get_current_utilization(current_time)
        remaining_pct = max(0.0, self.budget_pct - utilized)
        return remaining_pct * self.window_size

    def suggest_backoff(self, current_time=None):
        if not self.is_over_budget(current_time):
            return 0.0
        if not self.sensing_intervals:
            return 1.0
        if current_time is None:
            current_time = self.sensing_intervals[-1][1]
        current_time = float(current_time)
        oldest_end = self.sensing_intervals[0][1]
        backoff = oldest_end - (current_time - self.window_size)
        return max(0.1, float(backoff))

    def get_statistics(self):
        return {
            'total_sensing_time_s': self.total_sensing_time,
            'current_utilization_pct': self.get_current_utilization() * 100.0,
            'budget_pct': self.budget_pct * 100.0,
            'over_budget': self.is_over_budget(),
            'remaining_budget_s': self.get_remaining_budget(),
            'total_intervals': len(self.sensing_intervals),
            'window_size_s': self.window_size
        }


