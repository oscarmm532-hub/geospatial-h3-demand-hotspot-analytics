from matplotlib.patches import RegularPolygon
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist


def generate_urban_trip_events(n_trips: int = 14000, seed: int = 42) -> pd.DataFrame:
  """Simula solicitudes de movilidad urbana con focos de demanda y tráfico disperso."""
  rng = np.random.default_rng(seed)

  # Centro urbano de referencia (Quito / eje metropolitano)
  center_lat, center_lon = -0.1807, -78.4678

  # 4 núcleos de alta demanda (financiero, aeropuerto/norte, universitario, centro histórico)
  hubs = [
      (-0.1765, -78.4802, 0.011, 0.34),
      (-0.1450, -78.4720, 0.013, 0.24),
      (-0.2050, -78.4920, 0.012, 0.20),
      (-0.1620, -78.4480, 0.014, 0.12),
  ]

  lats, lons = [], []
  for h_lat, h_lon, spread, weight in hubs:
    k = int(n_trips * weight)
    lats.append(rng.normal(h_lat, spread, size=k))
    lons.append(rng.normal(h_lon, spread, size=k))

  # Tráfico de fondo disperso en toda el área metropolitana
  rem = n_trips - sum(len(a) for a in lats)
  lats.append(rng.uniform(center_lat - 0.055, center_lat + 0.055, size=rem))
  lons.append(rng.uniform(center_lon - 0.055, center_lon + 0.055, size=rem))

  lat_arr = np.concatenate(lats)
  lon_arr = np.concatenate(lons)
  surge_multiplier = np.round(rng.lognormal(mean=0.18, sigma=0.22, size=n_trips).clip(1.0, 2.8), 2)

  return pd.DataFrame({
      "trip_id": [f"REQ-{100000 + i}" for i in range(n_trips)],
      "lat": lat_arr,
      "lon": lon_arr,
      "surge_multiplier": surge_multiplier,
  })


def latlon_to_hex_axial(
    lat: np.ndarray,
    lon: np.ndarray,
    lat0: float,
    lon0: float,
    hex_radius_km: float = 0.55,
):
  """Proyecta coordenadas WGS84 a km planos y asigna índices hexagonales axiales (q, r)."""
  km_per_deg_lat = 110.574
  km_per_deg_lon = 111.320 * np.cos(np.radians(lat0))

  x = (lon - lon0) * km_per_deg_lon
  y = (lat - lat0) * km_per_deg_lat

  # Conversión cartesiana -> coordenadas axiales de hexágonos pointy-top
  q_frac = (np.sqrt(3.0) / 3.0 * x - 1.0 / 3.0 * y) / hex_radius_km
  r_frac = (2.0 / 3.0 * y) / hex_radius_km
  s_frac = -q_frac - r_frac

  q_round = np.round(q_frac)
  r_round = np.round(r_frac)
  s_round = np.round(s_frac)

  q_diff = np.abs(q_round - q_frac)
  r_diff = np.abs(r_round - r_frac)
  s_diff = np.abs(s_round - s_frac)

  cond_q = (q_diff > r_diff) & (q_diff > s_diff)
  cond_r = (~cond_q) & (r_diff > s_diff)

  q = np.where(cond_q, -r_round - s_round, q_round).astype(int)
  r = np.where(cond_r, -q_round - s_round, r_round).astype(int)
  return q, r


def hex_axial_to_xy(q: np.ndarray, r: np.ndarray, hex_radius_km: float = 0.55):
  """Calcula el centroide cartesiano (x, y) en km de cada celda hexagonal (q, r)."""
  x = hex_radius_km * np.sqrt(3.0) * (q + r / 2.0)
  y = hex_radius_km * (3.0 / 2.0) * r
  return x, y


def compute_getis_ord_gi_star(values: np.ndarray, coords_xy: np.ndarray, bandwidth_km: float = 1.65) -> np.ndarray:
  """Calcula el estadístico z-score espacial Getis-Ord Gi* para detección de Hotspots."""
  n = len(values)
  dist_matrix = cdist(coords_xy, coords_xy)
  # Matriz de pesos espaciales binaria incluyendo la celda focal i (d <= bandwidth)
  W = (dist_matrix <= bandwidth_km).astype(float)

  x_bar = np.mean(values)
  s = np.std(values, ddof=0)

  z_scores = np.zeros(n, dtype=float)
  for i in range(n):
    w_i = W[i]
    sum_w = np.sum(w_i)
    sum_w2 = np.sum(w_i**2)
    denom = s * np.sqrt(max((n * sum_w2 - sum_w**2) / max(n - 1, 1), 1e-8))
    num = np.sum(w_i * values) - x_bar * sum_w
    z_scores[i] = num / denom

  return z_scores


def run_geospatial_hotspot_pipeline():
  df = generate_urban_trip_events()
  lat0, lon0 = float(df["lat"].mean()), float(df["lon"].mean())
  hex_radius = 0.52

  q, r = latlon_to_hex_axial(df["lat"].values, df["lon"].values, lat0, lon0, hex_radius_km=hex_radius)
  df["hex_q"] = q
  df["hex_r"] = r
  df["hex_id"] = [f"HEX_{qi}_{ri}" for qi, ri in zip(q, r)]

  hex_agg = (
      df.groupby(["hex_id", "hex_q", "hex_r"], as_index=False)
      .agg(
          trip_demand=("trip_id", "count"),
          avg_surge=("surge_multiplier", "mean"),
      )
  )

  cx, cy = hex_axial_to_xy(hex_agg["hex_q"].values, hex_agg["hex_r"].values, hex_radius_km=hex_radius)
  hex_agg["cx_km"] = cx
  hex_agg["cy_km"] = cy

  # Estadístico Getis-Ord Gi* (z-score de agrupamiento espacial significativo)
  coords_xy = hex_agg[["cx_km", "cy_km"]].values
  gi_z = compute_getis_ord_gi_star(hex_agg["trip_demand"].values, coords_xy, bandwidth_km=1.60)
  hex_agg["gi_star_z"] = np.round(gi_z, 3)

  conditions = [
      hex_agg["gi_star_z"] >= 2.58,
      (hex_agg["gi_star_z"] >= 1.96) & (hex_agg["gi_star_z"] < 2.58),
      hex_agg["gi_star_z"] <= -1.96,
  ]
  labels = [
      "Hotspot (99% Conf.)",
      "Hotspot (95% Conf.)",
      "Coldspot (95% Conf.)",
  ]
  hex_agg["spatial_cluster"] = np.select(conditions, labels, default="Not Significant")

  hotspots_99 = hex_agg[hex_agg["gi_star_z"] >= 2.58]
  top_hex = hex_agg.sort_values(by="trip_demand", ascending=False).head(5)

  print("=== Geospatial Hexagonal Tessellation & Getis-Ord Gi* Report ===")
  print(f"Total Mobility Requests: {len(df):,} | Active Hexagonal Cells: {len(hex_agg)}")
  print(f"Statistically Significant Hotspots (p < 0.01): {len(hotspots_99)} hexagons")
  print(f"Share of Urban Demand Captured by 99% Hotspots: {hotspots_99['trip_demand'].sum() / len(df) * 100:.1f}%")
  print("\nTop 5 Peak Demand Hexagons:\n", top_hex[["hex_id", "trip_demand", "avg_surge", "gi_star_z"]].to_string(index=False))

  # Gráfico doble: Mapa Coroplético Hexagonal de Demanda + Mapa Estadístico Getis-Ord Gi*
  fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2), dpi=150)

  # Panel 1: Densidad de demanda por celda hexagonal
  max_dem = hex_agg["trip_demand"].max()
  cmap_dem = plt.cm.YlOrRd
  for _, row in hex_agg.iterrows():
    color = cmap_dem(row["trip_demand"] / max_dem)
    poly = RegularPolygon(
        (row["cx_km"], row["cy_km"]),
        numVertices=6,
        radius=hex_radius,
        orientation=0.0,
        facecolor=color,
        edgecolor="#cbd5e1",
        linewidth=0.5,
    )
    axes[0].add_patch(poly)

  sm1 = plt.cm.ScalarMappable(cmap=cmap_dem, norm=plt.Normalize(vmin=0, vmax=max_dem))
  sm1.set_array([])
  plt.colorbar(sm1, ax=axes[0], fraction=0.046, pad=0.04, label="Trip Requests per Hexagon")
  axes[0].set_xlim(hex_agg["cx_km"].min() - 1.0, hex_agg["cx_km"].max() + 1.0)
  axes[0].set_ylim(hex_agg["cy_km"].min() - 1.0, hex_agg["cy_km"].max() + 1.0)
  axes[0].set_aspect("equal")
  axes[0].set_xlabel("East-West Offset (km)")
  axes[0].set_ylabel("North-South Offset (km)")
  axes[0].set_title("1. Hexagonal Spatial Demand Density (H3-Style Grid)", fontsize=10.8, fontweight="bold")

  # Panel 2: Clasificación Getis-Ord Gi* (Hotspots vs. Coldspots)
  palette = {
      "Hotspot (99% Conf.)": "#b91c1c",
      "Hotspot (95% Conf.)": "#f97316",
      "Not Significant": "#e2e8f0",
      "Coldspot (95% Conf.)": "#2563eb",
  }
  for _, row in hex_agg.iterrows():
    poly = RegularPolygon(
        (row["cx_km"], row["cy_km"]),
        numVertices=6,
        radius=hex_radius,
        orientation=0.0,
        facecolor=palette[row["spatial_cluster"]],
        edgecolor="#94a3b8",
        linewidth=0.45,
    )
    axes[1].add_patch(poly)

  legend_handles = [
      plt.Line2D([0], [0], marker="h", color="w", label=lbl, markerfacecolor=col, markersize=11)
      for lbl, col in palette.items()
  ]
  axes[1].legend(handles=legend_handles, loc="upper right", fontsize=8.5, framealpha=0.92)
  axes[1].set_xlim(hex_agg["cx_km"].min() - 1.0, hex_agg["cx_km"].max() + 1.0)
  axes[1].set_ylim(hex_agg["cy_km"].min() - 1.0, hex_agg["cy_km"].max() + 1.0)
  axes[1].set_aspect("equal")
  axes[1].set_xlabel("East-West Offset (km)")
  axes[1].set_ylabel("North-South Offset (km)")
  axes[1].set_title("2. Getis-Ord Gi* Spatial Hotspot Clusters", fontsize=10.8, fontweight="bold")

  plt.tight_layout()
  plt.savefig("geospatial_hotspot_report.png")
  print("\nGeospatial hotspot report saved as: geospatial_hotspot_report.png")


if __name__ == "__main__":
  run_geospatial_hotspot_pipeline()
