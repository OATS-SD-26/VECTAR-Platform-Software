"""Simulated GPS for local development only. Not connected to hardware."""

from __future__ import annotations

import math
import time
from typing import Any, Dict


# Approximate Purdue University / West Lafayette area (demo only).
_BASE_LAT = 40.4237
_BASE_LON = -86.9212
_BASE_ALT_M = 12.5


class SimulatedGPS:
    """
    Clearly labeled simulated GPS provider.

    Produces slowly varying lat/lon/alt so the dashboard looks live during demos.
    This does NOT communicate with MAVLink, NATS, or the flight controller.
    """

    SOURCE_LABEL = "SIMULATED GPS (local development — not live hardware)"

    def __init__(self) -> None:
        self.connected = True  # simulator is always "connected"
        self._t0 = time.time()

    def read(self) -> Dict[str, Any]:
        """Return simulated latitude, longitude, and altitude."""
        t = time.time() - self._t0
        # Tiny walk so values visibly change without looking like real flight data.
        lat = _BASE_LAT + 0.00005 * math.sin(t / 8.0)
        lon = _BASE_LON + 0.00005 * math.cos(t / 10.0)
        alt = _BASE_ALT_M + 0.4 * math.sin(t / 6.0)

        return {
            "latitude": round(lat, 7),
            "longitude": round(lon, 7),
            "altitude_m": round(alt, 2),
            "source": self.SOURCE_LABEL,
            "simulated": True,
            "connected": self.connected,
        }
