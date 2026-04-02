"""
SwingEdge — Data Cache
In-memory cache with TTL to avoid re-fetching the same data.
"""

import time
import threading


class DataCache:
    """Thread-safe in-memory cache with expiry."""

    def __init__(self, default_ttl=300):
        """
        Args:
            default_ttl: Time-to-live in seconds (default 5 minutes).
        """
        self._cache = {}
        self._lock = threading.Lock()
        self.default_ttl = default_ttl

    def get(self, key):
        with self._lock:
            if key in self._cache:
                entry = self._cache[key]
                if time.time() < entry["expires"]:
                    return entry["data"]
                else:
                    del self._cache[key]
        return None

    def set(self, key, data, ttl=None):
        if ttl is None:
            ttl = self.default_ttl
        with self._lock:
            self._cache[key] = {
                "data": data,
                "expires": time.time() + ttl,
                "created": time.time(),
            }

    def clear(self):
        with self._lock:
            self._cache.clear()

    def stats(self):
        with self._lock:
            total = len(self._cache)
            valid = sum(1 for v in self._cache.values() if time.time() < v["expires"])
            return {"total": total, "valid": valid}


# Global cache instance
price_cache = DataCache(default_ttl=300)      # 5 min for price data
indicator_cache = DataCache(default_ttl=300)   # 5 min for analyzed data
rs_cache = DataCache(default_ttl=600)          # 10 min for relative strength