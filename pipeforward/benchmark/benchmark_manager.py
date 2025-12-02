import os
import time
from typing import Dict, List, Union

import torch


class Benchmark:
    _instance: "Benchmark | None" = None
    _timers: Dict[str, float]
    _timers_sum: Dict[str, float]
    _timers_avg_total: Dict[str, float]
    _timers_avg_count: Dict[str, int]
    _values_saved: Dict[str, Union[float, int]]
    _values_avg_total: Dict[str, float]
    _values_avg_count: Dict[str, int]
    _lines: Dict[str, List[str]]

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)

            # Timers
            cls._instance._timers = {}
            cls._instance._timers_sum = {}
            cls._instance._timers_avg_total = {}
            cls._instance._timers_avg_count = {}

            # Values
            cls._instance._values_saved = {}
            cls._instance._values_avg_total = {}
            cls._instance._values_avg_count = {}

            # File
            cls._instance._lines = {}
        return cls._instance

    # Timers ---------------------------------------------------------------------------------------

    def start_timer(self, name: str):
        """
        Start a timer identified by 'name'.
        If the timer already exists and is running, it will be restarted.
        """
        self._timers[name] = time.perf_counter()

    def end_timer(self, name: str) -> float:
        """
        End the timer identified by 'name' and return the elapsed time in seconds.
        Raises KeyError if the timer was not started.
        """
        if name not in self._timers:
            raise KeyError(f"Timer '{name}' was not started.")

        start_time = self._timers.pop(name)
        elapsed = time.perf_counter() - start_time
        return elapsed

    def start_timer_sum(self, name: str):
        """
        Start a timer for accumulating total time
        """
        self.start_timer(name)

    def stop_timer_sum(self, name: str):
        """
        Stop timer and add elapsed time to the sum
        """
        elapsed = self.end_timer(name)
        if name not in self._timers_sum:
            self._timers_sum[name] = 0.0
        self._timers_sum[name] += elapsed

    def get_total_time(self, name: str) -> float:
        """
        Get the total accumulated time for a summed timer
        """
        return self._timers_sum.get(name, 0.0)

    def reset_total_time(self, name: str):
        self._timers_sum.pop(name, None)

    def start_timer_avg(self, name: str):
        """
        Start a timer for averaging multiple runs
        """
        self.start_timer(name)

    def stop_timer_avg(self, name: str):
        """
        Stop the timer and update total & count for averaging
        """
        elapsed = self.end_timer(name)
        if name not in self._timers_avg_total:
            self._timers_avg_total[name] = 0.0
            self._timers_avg_count[name] = 0
        self._timers_avg_total[name] += elapsed
        self._timers_avg_count[name] += 1

    def get_avg_time(self, name: str) -> float:
        """
        Return average time for a given timer name
        """
        total = self._timers_avg_total.get(name, 0.0)
        count = self._timers_avg_count.get(name, 0)
        if count == 0:
            return 0.0
        return total / count

    def reset_avg_time(self, name: str):
        self._timers_avg_total.pop(name, None)
        self._timers_avg_count.pop(name, None)

    # Values -------------------------------------------------------------------------------------------

    def save_value(self, name: str, value: Union[float, int]):
        """
        Save a value
        """
        self._values_saved[name] = value

    def get_saved_value(self, name: str):
        """
        Save a value
        """
        return self._values_saved.get(name, 0.0)
        

    def avg_value(self, name: str, value: Union[float, int]):
        """
        Average a value
        """
        if name not in self._values_avg_total:
            self._values_avg_total[name] = 0.0
            self._values_avg_count[name] = 0
        self._values_avg_total[name] += value
        self._values_avg_count[name] += 1

    def get_avg_value(self, name: str):
        total = self._values_avg_total.get(name, 0.0)
        count = self._values_avg_count.get(name, 0)
        if count == 0:
            return 0.0
        return total / count

    def reset_avg_value(self, name: str):
        self._values_avg_total.pop(name, None)
        self._values_avg_count.pop(name, None)

    def save_line(self, name: str, value: str):
        """
        Append line to name
        """
        if name not in self._lines:
            self._lines[name] = []

        self._lines[name].append(value)

    # Misc -----------------------------------------------------------------------------------------

    def get_device_peak_mem(self):
        if not torch.cuda.is_available():
            return 0
        peak_bytes = torch.cuda.max_memory_allocated(torch.cuda.current_device())
        return peak_bytes

    def reset_device_peak_mem(self):
        if not torch.cuda.is_available():
            return
        torch.cuda.reset_peak_memory_stats(torch.cuda.current_device())

    # Saving ---------------------------------------------------------------------------------------

    def flush(self, filename: str):
        """
        Flush all buffered lines to files named '{filename}.{key}.csv'.

        For each key in self._lines:
        - Open (or create) file in append mode
        - Append all stored lines
        - Clear stored list
        """
        if not self._lines:
            return

        for key, lines in self._lines.items():
            if not lines:
                continue

            out_name = f"{filename}.{key}.csv"
            (
                os.makedirs(os.path.dirname(out_name), exist_ok=True)
                if os.path.dirname(out_name)
                else None
            )

            with open(out_name, "a", encoding="utf-8") as f:
                for line in lines:
                    f.write(f"{line}\n")

            self._lines[key].clear()
