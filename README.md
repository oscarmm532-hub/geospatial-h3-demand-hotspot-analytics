# Geospatial Hexagonal Demand & Hotspot Analytics (Getis-Ord Gi*)

A geospatial mobility and dispatch analytics pipeline built with **Python**, **SciPy**, **Pandas**, and **Matplotlib** that indexes raw GPS trip requests into uniform **axial hexagonal grids (H3-style spatial tessellation)** and detects statistically significant demand clusters via the **Getis-Ord $G_i^*$ local spatial autocorrelation statistic**.

## Pipeline Architecture
```mermaid
flowchart LR
    A[Urban GPS Mobility Events<br/>Lat/Lon & Surge Multipliers] --> B[Planar Metric Projection<br/>Axial Hexagonal Indexing (q, r)]
    B --> C[Spatial Aggregation<br/>Trip Density & Mean Surge per Cell]
    C --> D[Getis-Ord Gi* Statistic<br/>Hotspot (95%/99%) & Coldspot Z-Scores]
    D --> E[Geospatial Choropleth Report<br/>Demand Density & Hotspot Clusters]
```

## Geospatial Demand & Hotspot Report
![Geospatial Hexagonal Hotspot Report](<img width="440" height="206" alt="image" src="https://github.com/user-attachments/assets/dd75ef7f-717c-47d7-bf90-7ebb3eaa40cf" />
)

## Project Structure
* `src/geospatial_hex_hotspots.py` — Simulates 14,000 metropolitan mobility requests across multi-centric demand hubs, converts WGS84 coordinates into uniform axial hexagonal cells, computes pairwise spatial weight matrices and local Getis-Ord $G_i^*$ z-scores, and renders `geospatial_hotspot_report.png`.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Distortion-Free Hexagonal Tessellation:** Replaces rectangular lat/lon grids with uniform axial hexagonal indexing $(q, r)$, ensuring equidistant neighbor centroids for unbiased spatial smoothing and dispatch radius estimation.
* **Statistical Hotspot Detection ($G_i^*$):** Separates true high-demand clusters ($z \ge 1.96$ and $z \ge 2.58$) from random spatial noise, quantifying the exact share of metropolitan demand concentrated inside peak 99%-confidence zones.
* **Fleet Rebalancing Intelligence:** Identifies adjacent *Coldspot* cells ($z \le -1.96$) to guide proactive driver repositioning toward high-surge *Hotspots*.

## How to Run Locally
```bash
git clone [https://github.com/oscarmm532-hub/geospatial-h3-demand-hotspot-analytics.git](https://github.com/oscarmm532-hub/geospatial-h3-demand-hotspot-analytics.git)
cd geospatial-h3-demand-hotspot-analytics
pip install -r requirements.txt
python src/geospatial_hex_hotspots.py
```
