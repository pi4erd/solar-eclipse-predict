"""
Solar eclipse predictor.

Input : physical/orbital parameters of Sun, Earth, Moon at an epoch, time since epoch, lat/lon.
Output: eclipse obscuration (fraction of the Sun's disk area covered, 0..1) plus extras.

Units: km, kg, days, degrees (angles in the public API). Longitude is east-positive.
Model: two Keplerian orbits (Earth-Moon barycenter around Sun, Moon around Earth) with
linear precession of node/perigee, rotating oblate Earth, topocentric geometry.
"""
from __future__ import annotations
from typing import Any

from dataclasses import dataclass, field
from datetime import datetime
from skyfield import almanac
from skyfield.framelib import itrs
from skyfield.toposlib import ITRSPosition

import skyfield.api as sf
import numpy as np
import json


@dataclass
class EclipseResult:
    obscuration: np.ndarray  # fraction of solar disk AREA covered
    magnitude: np.ndarray  # fraction of solar DIAMETER covered (>1 for total)
    separation: np.ndarray  # Sun-Moon centre separation
    sun_radius: np.ndarray
    moon_radius: np.ndarray
    sun_altitude: np.ndarray

    @property
    def visible(self):
        # this function determines whether the eclipse is visible
        # -0.833 is the adjustment of when the eclipse is still considered
        # as daytime, like sunset or sunrise (due to atmospheric refraction mostly)
        # real values vary with temperature and pressure
        return self.sun_altitude > np.radians(-0.833)
    
    @property
    def separation_deg(self):
        return np.degrees(self.separation)

    @property
    def sun_radius_deg(self):
        return np.degrees(self.sun_radius)

    @property
    def moon_radius_deg(self):
        return np.degrees(self.moon_radius)


def _overlap_fraction(
    rs: np.ndarray | float,
    rm: np.ndarray | float,
    d: np.ndarray | float,
) -> np.ndarray:
    """A utility function that calculates the fraction of the Sun's disk
    area covered by the Moon's disk from 0 to 1 (planar small-angle).
    
    rs: Angular sun radius (radians)
    rm: Angular moon radius (radians)
    d: Separation angle (radians)
    """
    # This function is written so that calculations can be vectorized, hence numpy
    rs, rm, d = np.broadcast_arrays(*(np.asarray(x, float) for x in (rs, rm, d)))
    output = np.zeros(d.shape) # our fractions we want
    
    full = d <= np.abs(rs - rm)
    output[full] = np.minimum(1.0, rm[full] ** 2 / rs[full] ** 2) # area ratio
    
    partial_overlap = ~full & (d < rs + rm) # q: is there any overlap at all?
    # leave only those with overlap
    rs, rm, d = rs[partial_overlap], rm[partial_overlap], d[partial_overlap]

    # overlap angular distance
    # these 4 terms calculate the area of the lens shape formed during overlap
    # see https://mathworld.wolfram.com/Circle-CircleIntersection.html
    frac_sun = np.clip((d**2 + rs**2 - rm**2) / (2 * d * rs), -1, 1)
    frac_moon = np.clip((d**2 + rm**2 - rs**2) / (2 * d * rm), -1, 1)
    kite_area_sq = (-d + rs + rm) * (d + rs - rm) * (d - rs + rm) * (d + rs + rm)
    lens_area = rs**2 * np.arccos(frac_sun) \
              + rm**2 * np.arccos(frac_moon) \
              - 0.5 * np.sqrt(np.maximum(kite_area_sq, 0))
    
    output[partial_overlap] = lens_area / (np.pi * rs**2)
    return output


@dataclass
class FindEclipseResult:
    t_max: float | np.ndarray
    """Time of maxima"""
    t_start: float | np.ndarray
    """Time of the beginning of overlap"""
    t_end: float | np.ndarray
    """Time of the end of overlap"""
    res: EclipseResult
    """Eclipse result parameters"""


_ts: sf.Timescale = sf.load.timescale()
_eph: Any = sf.load("de440s.bsp")  # ~32 MB, cached; covers 1849-2150


@dataclass
class EclipseModel:
    sun_radius: float = 695700.0  # km
    moon_radius: float = 1737.4  # km
    
    @property
    def earth_radius(self) -> float | np.float64:
        rad = sf.wgs84.radius.km # km
        assert isinstance(rad, (float, np.float64))
        return rad
    
    @property
    def earth_polar_radius(self) -> float | np.float64:
        rad = self.earth_radius * (1 - 1 / sf.wgs84.inverse_flattening)
        assert isinstance(rad, (float, np.float64))
        return rad

    def at(self, t, lat, lon, h=0.0) -> EclipseResult:
        """Calculate solar eclipse result from time, lat and lon.
        
        t: days since J2000.0 TT (scalar or array);
        lat: latitude in degrees
        lon: longitude in degrees
        h: elevation of observer from sea level, in km
        """
        t = np.asarray(t, float)
        tt = _ts.tt_jd(2451545.0 + t) # time converted
        
        observer = (_eph["earth"] + sf.wgs84.latlon(lat, lon, elevation_m=h * 1000)).at(tt)
        sun = observer.observe(_eph["sun"]).apparent()
        moon = observer.observe(_eph["moon"]).apparent()
        
        # get the angular size of sun and moon, as seen from Earth's location
        rs = np.arcsin(self.sun_radius / sun.distance().km)
        rm = np.arcsin(self.moon_radius / moon.distance().km)
        
        # convenient functions that sf provides to calculate angular separation
        sep = sun.separation_from(moon).radians
        alt = sun.altaz()[0].radians # angular altitude of the sun above horizon
        
        return EclipseResult(
            obscuration=_overlap_fraction(rs, rm, sep),
            magnitude=np.maximum((rs + rm - sep) / (2 * rs), 0),
            separation=sep,
            sun_radius=rs,
            moon_radius=rm,
            sun_altitude=alt,
        )

    def find_eclipses(
        self,
        t0, t1,
        lat, lon,
        h=0.0,
        step_min=10.0,
        visible_only=True
    ) -> list[FindEclipseResult]:
        """Finds local eclipse maxima at a location in [t0, t1] (days in j2000).
        """
        MINUTES_PER_DAY = 1440.0
        TERNARY_ITERATIONS = 60
        BISECT_ITERATIONS = 60
        HALF_WINDOW = 3 / 24 # useful for finding eclipse start and end times (within 3 hours of t_max)

        def _contact_gap(t):
            r = self.at(t, lat, lon, h)
            return r.separation - (r.sun_radius + r.moon_radius)

        def _find_contact(a, b):
            gap_start = _contact_gap(a)
            for _ in range(BISECT_ITERATIONS):
                m = (a + b) / 2
                gap_middle = _contact_gap(m)
                
                if gap_start * gap_middle <= 0:
                    b = m
                else:
                    a, gap_start = m, gap_middle
            return (a + b) / 2
        
        def separation_at(t):
            return self.at(t, lat, lon, h).separation_deg
        
        ts = np.arange(t0, t1, step_min / MINUTES_PER_DAY)
        sep = np.atleast_1d(separation_at(ts))
        
        is_minimum = (sep[1:-1] <= sep[:-2]) & (sep[1:-1] < sep[2:])
        idx = np.flatnonzero(is_minimum) + 1
        
        eclipses = []
        for i in idx:
            lo, hi = ts[i - 1], ts[i + 1]
            # find maxima in a time period [lo; hi]
            for _ in range(TERNARY_ITERATIONS):
                third = (hi - lo) / 3
                a, b = lo + third, hi - third
                
                if separation_at(a) < separation_at(b):
                    hi = b
                else:
                    lo = a
            
            t_max = 0.5 * (lo + hi)
            res = self.at(t_max, lat, lon, h)
            if res.obscuration > 0 and (res.visible or not visible_only):
                # keep only the eclipses which obscuration is >0, so area obscured
                # is non-zero. Also, filter by whether visible from Earth location
                # or obscured by the Earth itself
                eclipses.append(FindEclipseResult(
                    t_max=t_max,
                    t_start=_find_contact(t_max - HALF_WINDOW, t_max),
                    t_end=_find_contact(t_max, t_max + HALF_WINDOW),
                    res=res,
                ))
        
        return eclipses

    def _nearest_ellipsoid_intersection(
        self,
        origin: np.ndarray,
        direction: np.ndarray
    ) -> np.ndarray | None:
        """Nearest point intersection with Earth ellipsoid from origin into direction.
        
        origin: np.ndarray, shape (3,), ITRS position in km
        direction: np.ndarray, shape (3,), direction vector in ITRS frame
        Returns: np.ndarray, shape (3,), intersection point in ITRS, km, or None if the line misses
        """
        inv_radii_sq = np.array([
            1 / self.earth_radius**2,
            1 / self.earth_radius**2,
            1 / self.earth_polar_radius**2,
        ])
    
        a = np.sum(inv_radii_sq * direction * direction)
        b = 2 * np.sum(inv_radii_sq * origin * direction)
        c = np.sum(inv_radii_sq * origin * origin) - 1
    
        discriminant = b * b - 4 * a * c
        if discriminant < 0:
            return None
    
        distance = (-b - np.sqrt(discriminant)) / (2 * a)
        return origin + direction * distance
    
    def shadow_point(self, t):
        """Sub-shadow point (lat, lon in deg) at Skyfield Time t, or None if the axis misses Earth."""
        earth = _eph["earth"].at(t)
        
        sun = earth.observe(_eph["sun"]).frame_xyz(itrs).km   # sun in itrs
        moon = earth.observe(_eph["moon"]).frame_xyz(itrs).km # moon in itrs

        # normalized direction from Sun to Moon
        shadow_axis = (moon - sun) / np.linalg.norm(moon - sun)
        
        surface_point = self._nearest_ellipsoid_intersection(moon, shadow_axis)
        if surface_point is None:
            return None
        
        position = ITRSPosition(sf.Distance(km=surface_point)).at(t)
        lat, lon = sf.wgs84.latlon_of(position)
        return lat.degrees, lon.degrees
    
    def candidate_eclipses(self, t0: sf.Time, t1: sf.Time, max_sep_deg=1.7) -> list[sf.Time]:
        """Finds the new moons that might potentially be an eclipse (separated by threshold).
        
        t0: Start of time period.
        t1: End of time period.
        max_sep_deg: Separation threshold
        """
        earth, sun, moon = _eph["earth"], _eph["sun"], _eph["moon"]
        
        times, phases = almanac.find_discrete(t0, t1, almanac.moon_phases(_eph))
        
        output = []
        
        for t in times[phases == 0]:
            e = earth.at(t)
            sep = e.observe(sun).apparent().separation_from(
                e.observe(moon).apparent()).degrees
            if sep < max_sep_deg:
                output.append(t)
        return output


def to_j2000(t) -> sf.Time:
    J2000_JD = 2451545.0 # Julian Date of J2000 epoch
    return _ts.tt_jd(J2000_JD + t)


def main() -> None:
    model = EclipseModel()
    
    t0 = _ts.utc(2014, 1, 1)
    t1 = _ts.utc(2017, 1, 1)
    t0_date, t1_date = t0.utc_datetime(), t1.utc_datetime()
    assert isinstance(t0_date, datetime) and isinstance(t1_date, datetime)
    
    lat, lon = 71.2, -97.2
    
    eclipses_at_location = []
    eclipses_list = []
    for t in model.candidate_eclipses(t0, t1):
        tj = float(t.tt) - 2451545.0
        
        eclipse_data: dict | None = None
        for result in model.find_eclipses(tj - 1, tj + 1, lat, lon):
            t_max, r = result.t_max, result.res
            when = to_j2000(t_max).utc_datetime()
            print(f"{when:%Y-%m-%d %H:%M:%S} UTC  obscuration={r.obscuration:.3f}")
            
            start_time = to_j2000(result.t_start).utc_datetime()
            end_time = to_j2000(result.t_end).utc_datetime()
            
            assert isinstance(when, datetime)
            assert isinstance(start_time, datetime)
            assert isinstance(end_time, datetime)
            
            if eclipse_data is None:
                eclipse_data = {
                    "datetimes": {
                        "start": start_time.isoformat(), # TODO
                        "end": end_time.isoformat(),
                        "maxima": when.isoformat(),
                    },
                    "obscuration": r.obscuration[()],
                    "magnitude": r.magnitude[()]
                }
            else:
                assert False, "TODO: What to do here, eclipse happened twice? " \
                              "Never happened so far, but you never know..."
        
        # if the eclipse_data is None, meaning the eclipse did not happen at
        # the location of interest, record only if eclipse is expected
        if eclipse_data is not None:
            eclipses_at_location.append(eclipse_data)
        
        track = []
        for dm in range(-180, 181, 2):
            tt = _ts.tt_jd(t.tt + dm / 1440)
            p = model.shadow_point(tt)

            t_date = tt.utc_datetime()
            assert isinstance(t_date, datetime)
            
            if p:
                track.append({
                    "t": t_date.isoformat(),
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
            # the eclipse was either partial (no umbra) or wasn't possible
            # TODO: partial eclipse modelling
            pass

    with open("eclipses_data.json", "w") as f:
        json.dump({
            "range": {
                "from": t0_date.isoformat(),
                "to": t1_date.isoformat(),
            },
            "eclipses": eclipses_list,
        }, f, indent=2)
    print("Saved potential eclipses data to eclipses_data.json")

    with open("eclipses_at_location.json", "w") as f:
        json.dump({
            "range": {
                "from": t0_date.isoformat(),
                "to": t1_date.isoformat(),
            },
            "lat": lat,
            "lon": lon,
            "eclipses": eclipses_at_location,
        }, f, indent=2)
    print("Saved eclipses at location to eclipses_at_location.json")


if __name__ == "__main__":
    main()
