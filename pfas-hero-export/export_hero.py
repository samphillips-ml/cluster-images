"""Export everything fig_hero.py (hero map + setup map) uses as plain arrays.
Writes only into presentation_figures/export/. Run via export_hero.slurm."""
import os, sys, json
import numpy as np
import pandas as pd
import netCDF4
from scipy.linalg import cho_factor, cho_solve

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
from pf_style import CACHE, ROOT, FINAL_NC, CONC_VMIN, CONC_VMAX, CONC_TICKS, CONC_TICKLABELS, RESID_LIM, RESID_CMAP, \
    LAND_COLOR, COAST_COLOR, RIVER_COLORS, RIVER_ORDER
import pf_data
sys.path.insert(0, os.path.join(ROOT, "simulation"))
from sources import RIVER_MOUTHS, BERING_STRAIT_LAT_RANGE, BERING_STRAIT_LON_RANGE  # read only

CAP_LAT, SD_FRAC = 87.5, 0.75

# ---------------- grid + 2015-2020 mean layer-1 PFOA (month by month, as fig_hero.py)
g = np.load(os.path.join(CACHE, "grid.npz"))
lat, lon, land = g["lat"], g["lon"], g["land_mask"].astype(bool)
f = netCDF4.Dataset(FINAL_NC)
t0, t1 = (2015 - 2004) * 12, (2021 - 2004) * 12
C = np.zeros((len(lat), len(lon)))
for t in range(t0, t1):
    C += np.array(f.variables["C_layer1"][t], dtype=np.float64)
C /= (t1 - t0)
f.close()
cap = np.broadcast_to(lat[:, None] >= CAP_LAT, land.shape)
pfoa = np.where(land | cap, np.nan, C)
lon2d, lat2d = np.meshgrid(lon, lat)

# ---------------- distance-GP posterior SD, evaluated directly at every ocean cell centre
df = pf_data.events()
st = pf_data.stations(df)
y = df.residual.values.astype(float)
elat, elon = df.lat.values, df.lon.values
ff = pd.read_csv(os.path.join(ROOT, "gp", "results", "ladder_full_fit_and_loso.csv")).set_index("model").loc["dist"]
s2, ell, c0, nug = float(ff.hp_s2_d), float(ff.hp_ell_km), float(ff.hp_c), float(ff.hp_nugget)
prior_sd = float(np.sqrt(s2 + c0))
K = s2 * np.exp(-pf_data.chordal_km(elat, elon) / ell) + c0
K[np.diag_indices(len(y))] += nug + 1e-10
cf = cho_factor(K, lower=True)
gp_sd = np.full(land.shape, np.nan)
idx = np.flatnonzero(~land.ravel())
qlat, qlon = lat2d.ravel()[idx], lon2d.ravel()[idx]
out = np.empty(len(idx))
for a in range(0, len(idx), 20000):
    b = slice(a, a + 20000)
    Ks = s2 * np.exp(-pf_data.chordal_km(qlat[b], qlon[b], elat, elon) / ell) + c0
    v = s2 + c0 - np.einsum("ij,ji->i", Ks, cho_solve(cf, Ks.T))
    out[b] = np.sqrt(np.maximum(v, 0))
gp_sd.ravel()[idx] = out
ocean = ~land & ~cap
w = np.cos(np.radians(lat2d))
frac = float(np.nansum(w[ocean] * (gp_sd[ocean] > SD_FRAC * prior_sd)) / w[ocean].sum())
print(f"prior SD {prior_sd:.5f}, threshold {SD_FRAC*prior_sd:.5f}, hatched ocean fraction (60-87.5N, area-weighted) {frac:.3f}")

np.savez_compressed(os.path.join(HERE, "hero_data.npz"),
                    lat2d=lat2d.astype(np.float32), lon2d=lon2d.astype(np.float32),
                    pfoa_mean=pfoa.astype(np.float32), gp_sd=gp_sd.astype(np.float32),
                    gp_prior_sd=np.float32(prior_sd), land_mask=land)

# ---------------- stations: the 123 PFOA residual stations + the other PFAS sites >= 60N
obs = pd.read_csv(os.path.join(ROOT, "data", "master_pfas_observations.csv"))
arc = obs[obs.lat >= 60][["lat", "lon"]].round(4).drop_duplicates()
key = set(zip(st.lat.round(4), st.lon.round(4)))
other = arc[[(a, b) not in key for a, b in zip(arc.lat, arc.lon)]].sort_values(["lat", "lon"]).reset_index(drop=True)
res = pd.DataFrame({"station_id": st.station_id.astype(str), "lat": st.lat, "lon": st.lon,
                    "mean_residual": st.mean_resid, "n_events": st.n_events.astype(int), "region": st.region6,
                    "is_pfoa_station": True})
oth = pd.DataFrame({"station_id": [f"site60_{i+1:02d}" for i in range(len(other))], "lat": other.lat, "lon": other.lon,
                    "mean_residual": np.nan, "n_events": 0, "region": "", "is_pfoa_station": False})
stations = pd.concat([res, oth], ignore_index=True)
stations.to_csv(os.path.join(HERE, "hero_stations.csv"), index=False, float_format="%.6g")
print(f"stations: {len(res)} PFOA residual stations + {len(oth)} other sites >= 60N = {len(stations)}")
print(f"  hero arc dots: {len(arc)}; residual stations matched in arc: {len(res) - len(key - set(zip(arc.lat, arc.lon)))}")

# ---------------- meta
r = pd.read_csv(os.path.join(ROOT, "data", "riverine_pfoa_flux.csv"))
load = r[r.year >= 2016].groupby(["river", "year"]).pfoa_flux_kg_month.sum().groupby("river").mean()
(la0, la1), (lo0, lo1) = BERING_STRAIT_LAT_RANGE, BERING_STRAIT_LON_RANGE
meta = {
    "source_script": "presentation_figures/scripts/fig_hero.py (hero map and setup map are both drawn there)",
    "simulation_file": os.path.relpath(FINAL_NC, ROOT),
    "grid": {"lat": [float(lat[0]), float(lat[-1]), float(lat[1] - lat[0])], "lon": [float(lon[0]), float(lon[-1]), float(lon[1] - lon[0])],
             "shape": list(land.shape), "note": "cell centres; arrays in hero_data.npz are [lat, lon]"},
    "pfoa_mean": {"variable": "C_layer1 (0-200 m layer)", "period": "2015-01 to 2020-12 monthly mean", "units": "ng/L",
                  "nan_where": "land, and lat >= 87.5 (drawn as a grey cap, colour #8c8c8c)"},
    "hero_map": {"figsize_in": [28, 25], "projection": "NorthPolarStereo", "central_longitude": -45,
                 "extent_lonlat": [-180, 180, 60, 90], "circular_boundary": True,
                 "land_color": LAND_COLOR, "coast_color": COAST_COLOR, "naturalearth_scale_used": "50m",
                 "gridlines": {"xlocs": list(range(-180, 180, 45)), "ylocs": [60, 70, 80]},
                 "cap_lat": CAP_LAT, "cap_color": "#8c8c8c",
                 "all_sites_dots": {"color": "0.45", "edgecolor": "white", "size_pt2": 55},
                 "residual_markers": {"size_pt2": 520, "edgecolor": "k", "draw_order": "ascending |mean_residual|"},
                 "labels": {"Mackenzie": {"xy": [69.6, -134.5], "text_at": [66.2, -118.0]},
                            "Bering Strait": {"xy": [66.4, -169.0], "text_at": [62.2, -180.0]},
                            "Fram Strait": {"xy": [79.0, -2.0], "text_at": [74.0, -27.0]},
                            "Siberian shelves": {"text_at": [75.2, 125.0], "rotation_deg": -18}},
                 "label_coords_order": "[lat, lon]"},
    "colorbar_concentration": {"cmap": "viridis", "under_color": "#1a0033", "norm": "LogNorm", "vmin": CONC_VMIN,
                               "vmax": CONC_VMAX, "extend": "both", "ticks": CONC_TICKS, "ticklabels": CONC_TICKLABELS,
                               "label": "simulated PFOA, 0-200 m layer (ng/L, log scale)",
                               "note": "ocean cells with value <= 0 or < vmin take the under colour"},
    "colorbar_residual": {"cmap": RESID_CMAP, "norm": "TwoSlopeNorm", "vcenter": 0.0, "vmin": -RESID_LIM,
                          "vmax": RESID_LIM, "extend": "both", "ticks": [-0.1, 0, 0.1], "units": "ng/L",
                          "sign_convention": "residual = observed - simulated; positive (red) = model too low"},
    "hatch": {"field": "gp_sd", "rule": "hatch where gp_sd > fraction * gp_prior_sd",
              "fraction": SD_FRAC, "prior_sd": prior_sd, "threshold": SD_FRAC * prior_sd,
              "pattern": "//", "hatch_color": "0.15", "contour_linewidth": 2.0,
              "hatched_fraction_of_ocean_60_87p5N_area_weighted": frac,
              "gp": {"kernel": "s2*exp(-d/ell) + c, d = chordal distance (km)", "s2": s2, "ell_km": ell, "c": c0,
                     "nugget": nug, "n_events": int(len(y)), "n_stations": int(len(st)),
                     "hyperparameters_from": "gp/results/ladder_full_fit_and_loso.csv (model 'dist')"}},
    "setup_map": {"figsize_in": [13, 7], "projection": "NorthPolarStereo", "central_longitude": -45,
                  "extent_lonlat": [-180, 180, 56, 90], "model_ocean_color": "#d6e9f5",
                  "boundary_60N": {"lat": 60.0, "full_circle": {"lon": [-180, 180], "style": "dashed", "color": "0.2",
                                                                  "meaning": "zero-PFOA inflow"},
                                   "atlantic_inflow_sector": {"lon": [-80, 40], "color": "#0072B2", "linewidth": 7}},
                  "bering_box": {"lat": [float(la0), float(la1)], "lon": [float(lo0), float(lo1)], "color": "#D55E00"},
                  "river_mouths": {rv: {"lat": float(RIVER_MOUTHS[rv][0]), "lon": float(RIVER_MOUTHS[rv][1]),
                                        "color": RIVER_COLORS[rv], "load_kg_per_yr_2016_2025": float(load[rv])}
                                   for rv in RIVER_ORDER},
                  "river_marker_area_pt2": "30 + 0.22 * load_kg_per_yr"},
    "land_geojson": {"files": ["ne_50m_land.geojson (scale the figures used)", "ne_110m_land.geojson"],
                     "crs": "EPSG:4326 lon/lat"},
}
with open(os.path.join(HERE, "hero_meta.json"), "w") as fh:
    json.dump(meta, fh, indent=2)

# ---------------- land polygons from cartopy's local Natural Earth cache (no download)
import cartopy.io.shapereader as shpreader
from shapely.geometry import mapping
for scale in ("50m", "110m"):
    path = shpreader.natural_earth(resolution=scale, category="physical", name="land")
    feats = [{"type": "Feature", "properties": {}, "geometry": mapping(geom)} for geom in shpreader.Reader(path).geometries()]
    with open(os.path.join(HERE, f"ne_{scale}_land.geojson"), "w") as fh:
        json.dump({"type": "FeatureCollection", "features": feats}, fh)
    print(f"ne_{scale}_land: {len(feats)} polygons from {path}")

# ---------------- report
d = np.load(os.path.join(HERE, "hero_data.npz"))
for k in d.files:
    a = d[k]
    print(f"  {k:12s} {str(a.shape):12s} {a.dtype}  NaN {int(np.isnan(a).sum()) if a.dtype.kind == 'f' else '-'}")
for fn in sorted(os.listdir(HERE)):
    print(f"  {fn:28s} {os.path.getsize(os.path.join(HERE, fn))/1e6:8.2f} MB")
