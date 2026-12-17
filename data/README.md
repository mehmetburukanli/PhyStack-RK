# Data

`profiles_qc.csv` is an unmodified copy of `processed/profiles_qc.csv` from

> Chouaf, A. (2026). Quality-controlled Argo temperature profiles and subsurface salinity on regular
> spatial lattices, North Atlantic, January-March 2023. Mendeley Data, Version 1.
> https://doi.org/10.17632/mhdd9nr54t.1

Licence: Creative Commons Attribution 4.0 International (CC BY 4.0),
https://creativecommons.org/licenses/by/4.0/. Please cite the dataset above when you use this file.

Source of the underlying data: Argo float data and metadata from the Global Data Assembly Centre
(Argo GDAC), SEANOE, https://doi.org/10.17882/42182. These data were collected and made freely
available by the International Argo Program and the national programs that contribute to it
(https://argo.ucsd.edu, https://www.ocean-ops.org). The Argo Program is part of the Global Ocean
Observing System.

## Content

834 quality-controlled profiles (one row per profile) from 99 floats, 60-10 deg W, 40-65 deg N,
1 January-31 March 2023.

| Column | Unit | Description |
|--------|------|-------------|
| `platform` | - | WMO float identifier |
| `cycle` | - | cycle number of the float |
| `lat`, `lon` | degrees north, degrees east | position of the profile (negative longitudes are west) |
| `time_utc` | ISO 8601, UTC | date and time of the profile |
| `time_s_since_1970` | s | the same, in seconds since 1970-01-01T00:00:00Z |
| `S100` | PSS-78 | practical salinity at 100 dbar (target) |
| `S1050` | PSS-78 | mean practical salinity over 10-50 dbar (target) |
| `T10`, `T15`, ..., `T200` | deg C (ITS-90) | in situ temperature interpolated at 10, 15, ..., 200 dbar (39 levels; model input) |
| `cell_15x15`, `cell_1deg`, `cell_10x10`, `cell_20x20` | - | lattice cell of the profile (not used by the models) |

Salinity is used only as the target; the models never see it as an input.
