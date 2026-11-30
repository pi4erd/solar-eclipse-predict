"""
Solar eclipse predictor.

Input : physical/orbital parameters of Sun, Earth, Moon at an epoch, time since epoch, lat/lon.
Output: eclipse obscuration (fraction of the Sun's disk area covered, 0..1) plus extras.

Units: km, kg, days, degrees (angles in the public API). Longitude is east-positive.
Model: two Keplerian orbits (Earth-Moon barycenter around Sun, Moon around Earth) with
linear precession of node/perigee, rotating oblate Earth, topocentric geometry.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from skyfield import almanac
from skyfield.framelib import itrs

import skyfield.api as sf
import numpy as np
import json

G = 6.6743e-20  # km^3 kg^-1 s^-2
SECONDS_PER_DAY = 86400.0
AU = 149597870.7  # km


@dataclass
class Body:
    radius: float  # km
    mass: float  # kg


@dataclass
class Orbit:
    """Elements at epoch. Angles in degrees, referenced to the ecliptic (fixed frame)."""
    a: float  # semi-major axis, km
    e: float
    i: float  # inclination
    raan: float  # longitude of ascending node
    argp: float  # argument of periapsis
    M0: float  # mean anomaly at epoch
    period: float | None = None  # anomalistic period, days; None -> Kepler's 3rd law
    raan_rate: float = 0.0  # deg/day
    argp_rate: float = 0.0  # deg/day


@dataclass
class EarthRotation:
    obliquity: float = 23.4392911  # deg
    gmst0: float = 280.46061837  # Greenwich sidereal angle at epoch, deg
    sidereal_day: float = 86164.0905  # s
    flattening: float = 1 / 298.257223563


@dataclass
class EclipseResult:
    obscuration: np.ndarray  # fraction of solar disk AREA covered
    magnitude: np.ndarray  # fraction of solar DIAMETER covered (>1 for total)
    separation_deg: np.ndarray  # Sun-Moon centre separation
    sun_radius_deg: np.ndarray
    moon_radius_deg: np.ndarray
    sun_altitude_deg: np.ndarray

    @property
    def visible(self):
        # this function determines whether the eclipse is visible
        # -0.833 is the adjustment of when the eclipse is still considered
        # as daytime, like sunset or sunrise
        # real values vary with temperature and pressure
        return self.sun_altitude_deg > -0.833


def _overlap_fraction(rs, rm, d):
    """Fraction of the Sun's disk area covered by the Moon's disk (planar small-angle)."""
    rs, rm, d = np.broadcast_arrays(*(np.asarray(x, float) for x in (rs, rm, d)))
    out = np.zeros(d.shape)
    full = d <= np.abs(rs - rm)
    out[full] = np.minimum(1.0, rm[full] ** 2 / rs[full] ** 2)
    part = (d > np.abs(rs - rm)) & (d < rs + rm)
    s, m, dd = rs[part], rm[part], d[part]
    c1 = np.clip((dd**2 + s**2 - m**2) / (2 * dd * s), -1, 1)
    c2 = np.clip((dd**2 + m**2 - s**2) / (2 * dd * m), -1, 1)
    k = (-dd + s + m) * (dd + s - m) * (dd - s + m) * (dd + s + m)
    area = s**2 * np.arccos(c1) + m**2 * np.arccos(c2) - 0.5 * np.sqrt(np.maximum(k, 0))
    out[part] = area / (np.pi * s**2)
    return out

_ts = sf.load.timescale()
_eph = sf.load("de440s.bsp")  # ~32 MB, downloaded once; covers 1849-2150


def to_j2000(*utc_args):
    # 2451545 is offset from start of julian calendar to j2000 ref point.
    # works fine, idk more, ai made it
    return float(_ts.utc(*utc_args).tt) - 2451545.0


@dataclass
class EclipseModel:
    sun_radius: float = 695700.0  # km
    moon_radius: float = 1737.4  # km

    def at(self, t, lat, lon, h=0.0) -> EclipseResult:
        """t: days since J2000.0 TT (scalar or array); lat/lon in deg; h in km."""
        t = np.asarray(t, float)
        tt = _ts.tt_jd(2451545.0 + (float(t) if t.ndim == 0 else t))
        o = (_eph["earth"] + sf.wgs84.latlon(lat, lon, elevation_m=h * 1000)).at(tt)
        s = o.observe(_eph["sun"]).apparent()
        m = o.observe(_eph["moon"]).apparent()
        rs = np.arcsin(self.sun_radius / s.distance().km)
        rm = np.arcsin(self.moon_radius / m.distance().km)
        sep = s.separation_from(m).radians
        alt = s.altaz()[0].radians
        deg = np.degrees
        return EclipseResult(
            obscuration=_overlap_fraction(rs, rm, sep)[()],
            magnitude=np.maximum((rs + rm - sep) / (2 * rs), 0)[()],
            separation_deg=deg(sep)[()], sun_radius_deg=deg(rs)[()],
            moon_radius_deg=deg(rm)[()], sun_altitude_deg=deg(alt)[()],
        )

    # ------------------------------------------------------------------ search
    def find_eclipses(self, t0, t1, lat, lon, h=0.0, step_min=10.0, visible_only=True):
        """Local eclipse maxima at a location in [t0, t1] (days). Returns [(t, EclipseResult)]."""
        ts = np.arange(t0, t1, step_min / 1440.0)
        sep = np.atleast_1d(self.at(ts, lat, lon, h).separation_deg)
        idx = np.where((sep[1:-1] <= sep[:-2]) & (sep[1:-1] < sep[2:]))[0] + 1
        found = []
        for i in idx:
            lo, hi = ts[i - 1], ts[i + 1]
            for _ in range(60):  # ternary search on separation
                a, b = lo + (hi - lo) / 3, hi - (hi - lo) / 3
                if self.at(a, lat, lon, h).separation_deg < self.at(b, lat, lon, h).separation_deg:
                    hi = b
                else:
                    lo = a
            tm = 0.5 * (lo + hi)
            res = self.at(tm, lat, lon, h)
            if res.obscuration > 0 and (res.visible or not visible_only):
                found.append((tm, res))
        return found


def shadow_point(t):
    """Sub-shadow point (lat, lon in deg) at Skyfield Time t, or None if the axis misses Earth."""
    e = _eph["earth"].at(t)
    sun = e.observe(_eph["sun"]).frame_xyz(itrs).km
    moon = e.observe(_eph["moon"]).frame_xyz(itrs).km
    d = (moon - sun) / np.linalg.norm(moon - sun)
    a, b = 6378.137, 6378.137 * (1 - 1 / 298.257223563)
    w = np.array([1 / a**2, 1 / a**2, 1 / b**2])
    A, B, C = np.sum(w * d * d), 2 * np.sum(w * moon * d), np.sum(w * moon * moon) - 1
    disc = B * B - 4 * A * C
    if disc < 0:
        return None
    p = moon + d * (-B - np.sqrt(disc)) / (2 * A)
    lon = np.degrees(np.arctan2(p[1], p[0]))
    e2 = 1 - (b / a) ** 2
    lat = np.arctan2(p[2], np.hypot(p[0], p[1]))
    for _ in range(5):
        N = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
        lat = np.arctan2(p[2] + e2 * N * np.sin(lat), np.hypot(p[0], p[1]))
    return np.degrees(lat), lon


def candidate_eclipses(t0, t1, max_sep_deg=1.7):
    """t0, t1: Skyfield Time objects. Returns Time of new moons that can cause an eclipse"""
    times, phases = almanac.find_discrete(t0, t1, almanac.moon_phases(_eph))
    earth, out = _eph["earth"], []
    for t in times[phases == 0]:
        e = earth.at(t)
        sep = e.observe(_eph["sun"]).apparent().separation_from(
            e.observe(_eph["moon"]).apparent()).degrees
        if sep < max_sep_deg:
            out.append(t)
    return out


def main() -> None:
    model = EclipseModel()
    
    t0 = _ts.utc(2014, 1, 1)
    t1 = _ts.utc(2017, 1, 1)
    lat, lon = 71.2, -97.2
    
    eclipses_at_location = []
    eclipses_list = []
    for t in candidate_eclipses(t0, t1):
        tj = float(t.tt) - 2451545.0
        
        eclipse_data: dict | None = None
        for tm, r in model.find_eclipses(tj - 1, tj + 1, lat, lon):
            when = _ts.tt_jd(2451545.0 + tm).utc_datetime()
            print(f"{when:%Y-%m-%d %H:%M:%S} UTC  obscuration={r.obscuration:.3f}")
            
            if eclipse_data is None:
                eclipse_data = {
                    "datetimes": {
                        "start": None, # TODO
                        "end": None,
                        "maxima": when.isoformat(),
                    },
                    "obscuration": r.obscuration,
                }
            else:
                assert False, "TODO: What to do here, eclipse happened twice?"
        
        # if the eclipse_data is None, meaning the eclipse did not happen at
        # the location of interest, record only if eclipse is expected
        if eclipse_data is not None:
            eclipses_at_location.append(eclipse_data)
        
        track = []
        for dm in range(-180, 181, 2):
            tt = _ts.tt_jd(t.tt + dm / 1440)
            p = shadow_point(tt)
            if p:
                track.append({
                    "t": tt.utc_datetime().isoformat(),
                    "lat": p[0],
                    "lon": p[1]
                })
        
        if track:
            eclipses_list.append({
                "range": {
                    "from": min(track, key=lambda x: x['t'])['t'],
                    "to": max(track, key=lambda x: x['t'])['t'],
                },
                "track": track,
            })
        else:
            print(f"Bad solar eclipse at {t.utc_datetime()}")
            pass # the eclipse was either partial (no umbra) or wasn't possible
        
    with open("eclipses_data.json", "w") as f:
        json.dump({
            "range": {
                "from": t0.utc_datetime().isoformat(),
                "to": t1.utc_datetime().isoformat(),
            },
            "eclipses": eclipses_list,
        }, f, indent=2)
    print("Saved potential eclipses data to eclipses_data.json")
    
    with open("eclipses_at_location.json", "w") as f:
        json.dump({
            "range": {
                "from": t0.utc_datetime().isoformat(),
                "to": t1.utc_datetime().isoformat(),
            },
            "lat": lat,
            "lon": lon,
            "eclipses": eclipses_at_location,
        }, f, indent=2)
    print("Saved eclipses at location to eclipses_at_location.json")


if __name__ == "__main__":
    main()
