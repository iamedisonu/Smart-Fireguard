# FireCube and the project proposal

The active interface is Streamlit. Pygame is optional legacy rendering/test
code, not a required application dependency. The current project retains the
original CA simulation and GA containment approach and adds a separate
scikit-learn regional hazard baseline using observations from FireCube.

The source is **FireCube 1.0**, by Ioannis Prapas, Spyros Kondylatos and Ioannis
Papoutsis: [official Zenodo release](https://zenodo.org/records/6475592), DOI
`10.5281/zenodo.6475592`, CC BY 4.0. The publisher describes daily, nominal
1 km data for Greece. This is not a US street map or a property-value dataset.

The extraction reads official HTTPS byte ranges into a bounded, resumable
cache. Full-file responses are rejected. The derived NetCDF contains source
values with their original coordinates, dates and units; there is no spatial
interpolation or synthetic replacement. The selected window covers Attica /
Evia and July–August observations during 2017–2021, with padding at original
HDF5 chunk boundaries. It is a limited convenience subset, not a representative
benchmark for all Greece. The source file itself ends August 29, 2021.

`data/raw/firecube/attica_evia_summer.provenance.json` records the official URL,
DOI, published parent checksum, source byte ranges, subset bounds, timestamps
and derived SHA-256. The complete 23.5 GB parent-file checksum is **not**
recomputed. The source identity/schema and exact HTTP range responses are
checked; all derived arrays are decoded before the completed file is promoted.

The random forest uses temperature, relative humidity, wind components,
precipitation and NDVI from day t to score the final burned footprint of fires assigned to start date
t+1. This follows the target definition in the [FireCube research paper](https://doi.org/10.1029/2022GL099368); it does not mean every footprint cell burns on that first day. Date gaps are excluded. Training years are 2017–2019;
validation is 2020; the held-out test is 2021. Only training negatives are
sampled. Validation and test keep their observed prevalence. The threshold is
selected on validation only. Reported average precision is compared with the
test prevalence; majority-class accuracy is not used to exaggerate performance.

Source `avg_rh` metadata says percent, while observed native values have a
0–1-like scale. Values are preserved as supplied; the report records feature
units and observed ranges. Composite timing and missing data remain source
limitations. Forest scores are uncalibrated and are not dispatch probabilities.

The reproducible pipeline lives in `fireguard.data.firecube` (extraction) and
`fireguard.data.firecube_model` (training/evaluation), with optional dependencies
in `requirements-firecube.txt`. Generated data and measured results stay under
ignored `data/raw/firecube/` and `reports/firecube/`. The measured report is
`reports/firecube/REPORT.md`; its JSON, model artifact, held-out predictions and
hashes are produced by the training command, not handwritten.

The editable street simulation remains synthetic. Its property values, roads,
hydrants, assumed feet-per-cell scale and crew motion do not come from FireCube.
The CA is not calibrated by this baseline, and the GA currently optimizes
firebreak placements, not a real fleet dispatch schedule. The dashboard compares
Random and A* vehicle routing without firebreaks. Historical FireCube results
are generated separately by the optional data pipeline.

The initial ignition-point experiment is archived under `reports/firecube-ignition-exploratory/`. It had very few positive labels and is not the main hazard model. Its original subset and hash are preserved alongside the expanded subset.

The measured baseline falls below the held-out reference prevalence in average precision and has ROC AUC below 0.5. Validation has only two positive footprint cells. The model is explicitly marked `guidance_ready: false` and is not used by the street simulation or response routing. Broader data and a new evaluation protocol are needed before claiming predictive usefulness.
