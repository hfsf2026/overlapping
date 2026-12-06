# Calibration of Overlapping Jets at the HL-LHC

Starter material for the Hadronic Final State Forum 2026 (HFSF2026) project
[**Calibration of Overlapping Jets at the HL-LHC**](https://hfsf2026.github.io/projects/overlapping/).
At the HL-LHC (⟨μ⟩ = 200) a hard-scatter (HS) jet often overlaps with a genuine QCD jet from another proton-proton
interaction, either from the same bunch crossing (in-time pile-up, IT) or from a neighbouring one (out-of-time pile-up,
OOT). Unlike diffuse pile-up, these overlaps add *localised* energy that the average pile-up subtraction cannot remove.
The goal of the project is to disentangle the overlapping contributions with the spatial, longitudinal and temporal
structure of the calorimeter deposits (cells with time), tracks and vertices, and to recover the HS jet energy.
Benchmarks: the response pT(reco)/pT(HS), its resolution and its tails, as a function of the overlap ΔR and of the
pT ratio of the pile-up and HS jets.

## Quickstart

1. Get an account on SLAC's [S3DF](https://s3df.slac.stanford.edu) and log in to an interactive node (contact the
   workshop organisers if you do not have access).
2. Activate the shared environment: `source /sdf/data/atlas/g/HFSWorkshop/setup.sh`
3. Once: `bash /sdf/data/atlas/g/HFSWorkshop/install_kernel.sh` (installs the Jupyter kernel "HFSF2026 (shared env)").
4. Clone the repository and install the `nbstripout` filter, which removes notebook outputs before they are committed:
   ```bash
   git clone https://github.com/hfsf2026/overlapping.git
   cd overlapping
   nbstripout --install
   ```
5. Open the notebooks in `notebooks/` with the **"HFSF2026 (shared env)"** kernel.

On [S3DF OnDemand](https://s3df.slac.stanford.edu/ondemand): Jupyter → "Jupyter Instance", choose
"Custom Conda Environment..." and use the command `source /sdf/data/atlas/g/HFSWorkshop/setup.sh`.
The starter notebooks run on CPUs; for constituent-level models request a GPU through a SLURM partition such as `ampere`.

Useful environment variables: `HFSF_SAMPLE=vbf` (notebook 01 on the small VBF test file), `N_EVENTS=<n>` (for quick
tests: events read in notebook 01, jets read per file in notebook 02), `HFSF_THREADS` (CPU threads for xgboost and
PyTorch in notebook 02, default 4), `HFSF_PLOT_DIR` (where plots are saved, default `plots/` in the working directory,
i.e. `notebooks/plots/`; ignored by git).

## Data

All data are on S3DF under `/sdf/data/atlas/g/HFSWorkshop/data/` (`$HFSF_DATA`, set by `setup.sh`). Read the
[datasets documentation](https://github.com/hfsf2026/datasets) (`docs/superntuple.md`, `docs/foundation_h5.md`) first.

| Notebook | Sample | Path |
|---|---|---|
| 01 | HL-LHC ttbar SuperNtuple (event level, ROOT: cells with time, tracks, vertices, truth HS / IT / OOT jets), ⟨μ⟩ = 200 | `superntuple/ttbar/*.root` (`superntuple/vbf/` has a 100-event VBF test file) |
| 02 | Foundation H5 (jet level, with cluster / track / vertex arrays), mc21 Pythia8 dijets JZ1-JZ3, ⟨μ⟩ = 200 | `foundation_h5/mc21mu200/JZ1..JZ3/*.h5` (JZ4-JZ6 are also available) |

`common.py` (identical in all HFSF2026 repositories; the canonical copy is in hfsf2026/datasets) has the loaders and
helpers; `overlapping_utils.py` has the project-specific ones (overlap categories, cell-time moments, track-vertex
fractions, event display, plotting helpers). The notebooks import them as `C` and `U`; the same short names are used
below.

## Notebooks

* [`notebooks/01_overlap_categories.ipynb`](notebooks/01_overlap_categories.ipynb): classifies truth-matched PFlow
  jets as isolated / IT overlap / OOT overlap / IT + OOT overlap using the pile-up truth jets, measures the response
  vs the pT ratio of the overlapping pile-up jet (compared with isolated jets of the same HS-jet pT spectrum) and vs
  ΔR, and shows the signatures that can disentangle overlaps (cell times, track-vertex association, jet width) plus
  an event display.
* [`notebooks/02_baseline_correction.ipynb`](notebooks/02_baseline_correction.ipynb): trains a BDT (xgboost or
  sklearn) and a small MLP to predict the truth jet pT from reco-level jet, timing and vertex features, and compares
  the resolution with the standard calibration per overlap category, vs truth pT and vs the pT ratio of the
  overlapping pile-up jet.

## Conventions & pitfalls

* **Truth matching:** use `AntiKt4EMPFlowJets_truthHSJet_idx` (ΔR < 0.3, -999 = none), not `matchedTruth_*` or
  `*_response` (no ΔR requirement). In the H5 files `truthInTime_dR` / `truthOutOfTime_dR` are filled at *any* ΔR:
  apply ΔR < 0.4 yourself.
* **Pile-up truth jets are thresholded:** IT truth jets are stored above 10 GeV, OOT above 15 GeV, and the bunch
  crossing of an OOT jet is not stored. "Isolated" jets can still overlap with softer pile-up jets, and the pT ratio
  pT(PU)/pT(HS) is bounded from below by the thresholds, so it is strongly correlated with pT(HS): compare overlap jets
  with isolated jets *of the same pT(HS)* (`U.matched_reference`), not with all isolated jets.
* **PV0 is not always the hard-scatter vertex** at ⟨μ⟩ = 200: select `C.pv0_is_hs` (SuperNtuple) or
  `truthHS_closestVtxRank == 0` (H5) before trusting HS labels and PV0-based track variables.
* **Units and times:** SuperNtuple in GeV and **ps** (a LAr cell time of 0 means no time: use `C.cell_time_valid`);
  H5 files in MeV (`C.load_h5(..., gev=True)`, the default, converts energies and momenta to GeV) and **ns**.
  The SuperNtuple stores only cells with E > 0.5 GeV and E/σ_noise ≥ 2.
* **Tracks:** follow `AntiKt4EMPFlowJets_ghostTrack_idx` with `C.gather` (hand-made `ak.unflatten` recipes can easily
  shift jets without tracks into the next event). A few tracks are mis-measured with TeV-scale pT and dominate any pT
  sum: drop them with σ(q/p)/|q/p| < 0.5 (`C.pv_track_mask(..., max_rel_qoverp_err=0.5)`, `U.good_track_mask`) or
  clip track features (H5).
* **Truth only for labels and targets:** call `C.assert_no_truth(features)` before every fit, split by event number,
  evaluate on the test split. The mc21 standard calibration does not close at ⟨μ⟩ = 200: compare *resolutions*.
  Do not combine JZ slices with `mcEventWeight`: train unweighted and quote medians in bins of truth pT.

## Next steps / ideas

* **Constituent-level models:** DeepSets / attention models on cells (time, sampling, energy), clusters (`time`,
  moments), tracks (vertex association) and vertices, to learn which constituents belong to the overlapping pile-up jet.
* **Jet-by-jet subtraction** of the overlapping pile-up: classify cells / clusters / flow objects as HS, IT or OOT, or
  regress the pile-up energy inside the jet, and re-build the jet.
* **OOT with timing:** per-cell time classifiers, time-of-flight corrected cell times, and the dependence on the time
  separation between the overlapping interactions.
* **IT with tracking:** use the tracks of the dominant other vertex inside the jet to estimate and remove its neutral energy.
* **Beyond pT:** recover the jet direction (angular resolution), mass and substructure; study the dependence on η and μ.
* Compare everything with the standard ATLAS calibration and pile-up corrections, and quantify which detector
  information helps most (ablation studies).

## Reference outputs (executed examples)

Executed copies of the notebooks, with all printed outputs and figures, are on S3DF in
`/sdf/data/atlas/g/HFSWorkshop/examples/overlapping/`: open the `.ipynb` files (read-only) in Jupyter, or the `.html`
files in a browser. The individual figures are in `/sdf/data/atlas/g/HFSWorkshop/plots/overlapping/`. Both were
produced with the default settings of the notebooks.
They are **ATLAS internal**: look at them on S3DF, do not post them publicly, and never commit plots, data or
notebook outputs to this public repository (`nbstripout --install` takes care of the outputs).
