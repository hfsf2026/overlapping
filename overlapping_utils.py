"""Project-specific helpers for the starter notebooks of the HFSF2026 project
"Calibration of Overlapping Jets at the HL-LHC".

Generic helpers (data loading, matching, ``gather`` for index branches, statistics, plot style) live in
``common.py``, which is identical in every HFSF2026 repository. Its canonical copy is in
https://github.com/hfsf2026/datasets: make changes there rather than in this repository.

Contents
--------
overlap categories .. CATEGORIES, CATEGORY_COLORS, overlap_category()
SuperNtuple ......... take(), closest_reco_per_truth(), min_dr_to_others(), cell_time_moments(),
                      good_track_mask(), ghost_track_vertex_fractions(), draw_event_display()
foundation H5 ....... cluster_time_features(), vertex_features()
statistics & plots .. binned_response(), matched_reference(), errorbar_binned(), step_hist(), add_headroom(),
                      log_ticks()
"""
from __future__ import annotations

import awkward as ak
import numpy as np

import common as C

# =============================================================================
# Overlap categories (truth level: for labels and evaluation only)
# =============================================================================
CATEGORIES = ["isolated", "IT overlap", "OOT overlap", "IT + OOT overlap"]
# fixed colour per category, the same in both notebooks
CATEGORY_COLORS = {name: C.COLORS[i] for i, name in enumerate(CATEGORIES)}


def overlap_category(dr_it, dr_oot, max_dr: float = 0.4) -> np.ndarray:
    """Exclusive overlap category per jet from the distance to the nearest in-time (IT) and out-of-time (OOT)
    pile-up truth jet: 0 isolated, 1 IT overlap only, 2 OOT overlap only, 3 both (index into ``CATEGORIES``)."""
    it = np.asarray(dr_it) < max_dr
    oot = np.asarray(dr_oot) < max_dr
    return np.where(it & oot, 3, np.where(it, 1, np.where(oot, 2, 0)))


# =============================================================================
# SuperNtuple helpers (awkward arrays, one list per event)
# =============================================================================
def take(values: ak.Array, idx: ak.Array, fill=np.nan) -> ak.Array:
    """``values[idx]`` event by event, with ``fill`` where ``idx < 0`` (e.g. ``common.nearest_match`` found nothing).
    Safe for events in which ``values`` is empty. (For nested per-jet index lists such as
    ``AntiKt4EMPFlowJets_ghostTrack_idx`` use ``common.gather``.)"""
    ok = idx >= 0
    padded = ak.fill_none(ak.pad_none(values, 1, axis=1), fill)
    return ak.where(ok, padded[ak.where(ok, idx, 0)], fill)


def closest_reco_per_truth(truth_idx: ak.Array, dr: ak.Array) -> ak.Array:
    """Mask [event][reco jet] that keeps, for every truth jet, only the closest of the reco jets matched to it.

    A few truth jets are matched (ΔR < 0.3) by two reco jets, e.g. when the reco jet is split; without this mask,
    such a truth jet would be counted twice. ``truth_idx`` (e.g. ``jets.truthHSJet_idx``, all >= 0) and ``dr``
    (ΔR between the reco jet and its truth jet) are jagged like the reco jets.
    """
    counts = ak.to_numpy(ak.num(truth_idx, axis=1))
    event = np.repeat(np.arange(len(counts)), counts)
    t = ak.to_numpy(ak.flatten(truth_idx)).astype(np.int64)
    d = ak.to_numpy(ak.flatten(dr)).astype(np.float64)
    order = np.lexsort((d, t, event))  # sorted by event, then truth jet, then ΔR
    first = np.ones(len(order), dtype=bool)
    first[1:] = (event[order][1:] != event[order][:-1]) | (t[order][1:] != t[order][:-1])
    keep = np.zeros(len(order), dtype=bool)
    keep[order[first]] = True
    return ak.unflatten(keep, counts)


def min_dr_to_others(eta, phi, self_idx, eta_all, phi_all, pt_all, min_pt: float = 10.0) -> ak.Array:
    """ΔR from each object (events x n) to the closest *other* object with pT > ``min_pt`` in the collection it
    belongs to (``*_all``, events x m); the object itself (index ``self_idx``) is skipped.
    Returns inf if there is no such object. Used for the HS-jet isolation from other HS truth jets."""
    dr = C.pairwise_delta_r(eta, phi, eta_all, phi_all)
    i_self, j_other = ak.unzip(ak.cartesian([self_idx, ak.local_index(eta_all)], nested=True))
    _, pt_other = ak.unzip(ak.cartesian([self_idx, pt_all], nested=True))
    ok = (i_self != j_other) & (pt_other > min_pt)
    return ak.fill_none(ak.min(ak.where(ok, dr, np.inf), axis=-1), np.inf)


def cell_time_moments(jet_eta, jet_phi, events, max_dr: float = 0.4, t_cut: float = 10.0) -> dict:
    """Energy-weighted cell-time moments of the stored cells within ``max_dr`` of each jet axis.

    Only cells with a valid time (``common.cell_time_valid``) are used; times are converted from ps to **ns**.
    Needs: Cell_e, Cell_eta, Cell_phi, Cell_time, Cell_provenance, Cell_sampling.

    Returns flat numpy arrays (one entry per jet, in ``ak.flatten(jet_eta)`` order):
    ``t_mean`` [ns], ``t_rms`` [ns], ``f_oot`` = energy fraction in cells with abs(t) > ``t_cut`` ns,
    ``e_cells`` = summed energy of the used cells [GeV]. For jets without a cell with a valid time in the cone,
    the time moments and ``f_oot`` are NaN and ``e_cells`` is 0.
    """
    dr = C.pairwise_delta_r(jet_eta, jet_phi, events.Cell_eta, events.Cell_phi)  # events x jets x cells
    valid = C.cell_time_valid(events)
    _, e = ak.unzip(ak.cartesian([jet_eta, events.Cell_e], nested=True))
    _, t = ak.unzip(ak.cartesian([jet_eta, events.Cell_time / 1000.0], nested=True))
    _, ok = ak.unzip(ak.cartesian([jet_eta, valid], nested=True))
    w = ak.where((dr < max_dr) & ok, e, 0.0)

    def flat_sum(x):
        return ak.to_numpy(ak.flatten(ak.sum(x, axis=-1))).astype(np.float64)

    sw, swt, swt2 = flat_sum(w), flat_sum(w * t), flat_sum(w * t * t)
    sw_oot = flat_sum(ak.where(np.abs(t) > t_cut, w, 0.0))
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(sw > 0, swt / sw, np.nan)
        rms = np.sqrt(np.clip(swt2 / sw - mean ** 2, 0, None))
        f_oot = np.where(sw > 0, sw_oot / sw, np.nan)
    return {"t_mean": mean, "t_rms": rms, "f_oot": f_oot, "e_cells": sw}


def good_track_mask(events, min_pt: float = 1.0, max_rel_qoverp_err: float = 0.5) -> ak.Array:
    """Tracks used for the track-vertex fractions: ``Track_quality``, pT > ``min_pt`` [GeV] and
    sigma(q/p)/|q/p| < ``max_rel_qoverp_err``, which removes the rare mis-measured tracks with TeV-scale pT
    (same cleaning as ``common.pv_track_mask(..., max_rel_qoverp_err=...)``).
    Needs: Track_pt, Track_quality, Track_qOverP, Track_var_qOverP. Returns a jagged bool array."""
    rel_err = np.sqrt(np.abs(events.Track_var_qOverP)) / np.abs(events.Track_qOverP)
    good = events.Track_quality & (events.Track_pt > min_pt) & (rel_err < max_rel_qoverp_err)
    return ak.values_astype(ak.fill_none(good, False), bool)


def ghost_track_vertex_fractions(events, ghost_idx, pv0_mask, good_mask) -> dict:
    """Split the scalar pT sum of each jet's ghost-associated tracks by vertex.

    Only tracks with ``good_mask`` (e.g. ``good_track_mask(events)``) are used. A track counts as PV0 if
    ``pv0_mask`` is true (e.g. ``common.pv_track_mask(events)``); the other tracks are grouped by their reco vertex
    (``Track_recoVtx_idx`` > 0) or counted as "no vertex" (``Track_recoVtx_idx`` = -1). Tracks attached to PV0 in the
    vertex fit but outside the ``pv0_mask`` window enter only the total.
    The per-jet track lists are built with ``common.gather``. Needs: Track_pt, Track_recoVtx_idx.

    Returns flat numpy arrays (one entry per jet, in ``ak.flatten(ghost_idx, axis=1)`` order):
    ``sumpt`` [GeV], ``f_pv0`` (PV0 fraction), ``f_other`` (largest fraction from a single *other* reco vertex),
    ``f_novtx`` (fraction from tracks in no vertex). Fractions are NaN for jets without good tracks.
    """
    pt = C.gather(events.Track_pt, ghost_idx, fill=0.0)                 # [event][jet][track]
    vtx = C.gather(events.Track_recoVtx_idx, ghost_idx, fill=-1)
    good = C.gather(good_mask, ghost_idx, fill=False)
    pv0 = C.gather(pv0_mask, ghost_idx, fill=False)

    counts = ak.to_numpy(ak.flatten(ak.num(pt, axis=2)))  # tracks per jet
    n_jets = len(counts)
    jet = np.repeat(np.arange(n_jets), counts)
    p = ak.to_numpy(ak.flatten(ak.where(good, pt, 0.0), axis=None)).astype(np.float64)
    v = ak.to_numpy(ak.flatten(vtx, axis=None)).astype(np.int64)
    is_pv0 = ak.to_numpy(ak.flatten(pv0, axis=None)).astype(bool)

    total = np.bincount(jet, weights=p, minlength=n_jets)
    s_pv0 = np.bincount(jet, weights=p * is_pv0, minlength=n_jets)
    s_novtx = np.bincount(jet, weights=p * (~is_pv0 & (v < 0)), minlength=n_jets)
    # largest pT sum from one other vertex: sum per (jet, vertex) pair, then max per jet
    m = ~is_pv0 & (v > 0) & (p > 0)
    s_other = np.zeros(n_jets)
    if m.any():
        key = jet[m] * (v.max() + 1) + v[m]
        uniq, inverse = np.unique(key, return_inverse=True)
        np.maximum.at(s_other, uniq // (v.max() + 1), np.bincount(inverse, weights=p[m]))
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = lambda s: np.where(total > 0, s / total, np.nan)  # noqa: E731
        return {"sumpt": total, "f_pv0": frac(s_pv0), "f_other": frac(s_other), "f_novtx": frac(s_novtx)}


def draw_event_display(axes, event, cell_valid, track_good, track_pv0, eta0: float, phi0: float,
                       half_width: float = 0.9, t_max: float = 25.0, jet_radius: float = 0.4):
    """Two-panel (Δη, Δφ) display around ``(eta0, phi0)``: ``axes[0]`` calorimeter cells coloured by time
    (with a colour bar), ``axes[1]`` tracks coloured by vertex. Truth jets are drawn as circles of radius
    ``jet_radius`` (HS solid, in-time pile-up dashed, out-of-time pile-up dotted; the number is the truth pT in GeV)
    and reco PFlow jets as crosses.

    ``event`` is one entry of the events array (``ev[i]``); ``cell_valid`` / ``track_good`` / ``track_pv0`` are the
    matching entries of ``common.cell_time_valid(ev)``, ``good_track_mask(ev)`` and ``common.pv_track_mask(ev)``.
    Returns legend handles for the truth jets, the reco jets and the cell markers.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    def rel(eta, phi):
        return np.asarray(eta, dtype=float) - eta0, np.asarray(C.delta_phi(np.asarray(phi, dtype=float), phi0))

    def window(x, y, margin=0.0):
        return (np.abs(x) < half_width + margin) & (np.abs(y) < half_width + margin)

    # --- cells: marker area ~ energy, colour = time [ns]; hollow grey = no valid time
    ax = axes[0]
    x, y = rel(event.Cell_eta, event.Cell_phi)
    e = np.asarray(event.Cell_e, dtype=float)
    t = np.asarray(event.Cell_time, dtype=float) / 1000.0
    ok_t = np.asarray(cell_valid, dtype=bool)
    w = window(x, y)
    size = 12 + 10 * np.clip(e, 0, 40)
    ax.scatter(x[w & ~ok_t], y[w & ~ok_t], s=size[w & ~ok_t], facecolors="none", edgecolors="0.55", marker="s", lw=1)
    sc = ax.scatter(x[w & ok_t], y[w & ok_t], s=size[w & ok_t], c=np.clip(t[w & ok_t], -t_max, t_max),
                    cmap="coolwarm", vmin=-t_max, vmax=t_max, marker="s", edgecolors="0.3", linewidths=0.4)
    cax = make_axes_locatable(ax).append_axes("right", size="4%", pad=0.1)
    ax.figure.colorbar(sc, cax=cax).set_label("Cell time [ns]")

    # --- tracks: marker area ~ pT, colour = vertex association
    ax = axes[1]
    x, y = rel(event.Track_eta, event.Track_phi)
    pt = np.asarray(event.Track_pt, dtype=float)
    good = np.asarray(track_good, dtype=bool) & window(x, y)
    pv0 = np.asarray(track_pv0, dtype=bool)
    vtx = np.asarray(event.Track_recoVtx_idx)
    size = 12 + 10 * np.clip(pt, 0, 40)
    classes = [("no reco vertex", good & ~pv0 & (vtx < 0), "0.6"),
               ("other reco vertex", good & ~pv0 & (vtx > 0), C.COLORS[1]),
               (r"PV0 ($|\Delta z\,\sin\theta| < 1$ mm)", good & pv0, C.COLORS[0])]
    for label, m, col in classes:
        ax.scatter(x[m], y[m], s=size[m], color=col, alpha=0.85, edgecolors="white", linewidths=0.4, label=label)

    # --- truth jets (circles + truth pT) and reco jets (crosses) in both panels
    styles = [("TruthHSJet", "HS truth jet", C.COLORS[0], "-"),
              ("TruthITPUJet", "IT pile-up truth jet", C.COLORS[1], "--"),
              ("TruthOOTPUJet", "OOT pile-up truth jet", C.COLORS[2], ":")]
    # pT labels: HS above the circle, IT below, OOT to the right, so that coinciding circles stay readable
    offsets = {"TruthHSJet": (0, 1, "center", "bottom"), "TruthITPUJet": (0, -1, "center", "top"),
               "TruthOOTPUJet": (1, 0, "left", "center")}
    rx, ry = rel(event.AntiKt4EMPFlowJets_eta, event.AntiKt4EMPFlowJets_phi)
    for ax in axes:
        for prefix, _, col, ls in styles:
            tx, ty = rel(event[prefix + "_eta"], event[prefix + "_phi"])
            tpt = np.asarray(event[prefix + "_pt"], dtype=float)
            dx, dy, ha, va = offsets[prefix]
            for xi, yi, pti in zip(*(a[window(tx, ty, jet_radius)] for a in (tx, ty, tpt))):
                ax.add_patch(Circle((xi, yi), jet_radius, fill=False, color=col, ls=ls, lw=2.5))
                lx, ly = xi + dx * (jet_radius + 0.02), yi + dy * (jet_radius + 0.02)
                if abs(lx) < half_width - 0.05 and abs(ly) < half_width - 0.05:  # only labels inside the panel
                    ax.text(lx, ly, f"{pti:.0f}", ha=ha, va=va, fontsize=10)
        ax.scatter(rx[window(rx, ry)], ry[window(rx, ry)], marker="x", s=90, color="black", lw=2, zorder=5)
        ax.set_xlim(-half_width, half_width)
        ax.set_ylim(-half_width, half_width)
        ax.set_aspect("equal")
        ax.set_xlabel(r"$\eta - \eta_\mathrm{HS}$")
        ax.set_ylabel(r"$\Delta\phi$ to the HS truth jet [rad]")

    handles = [Line2D([], [], color=col, ls=ls, lw=2.5, label=label) for _, label, col, ls in styles]
    handles.append(Line2D([], [], color="black", marker="x", ls="none", ms=9, mew=2, label="PFlow jet axis"))
    handles.append(Line2D([], [], marker="s", ls="none", ms=9, color=sc.cmap(0.85), mec="0.3",
                          label="cell (area ~ energy, colour = time)"))
    handles.append(Line2D([], [], marker="s", ls="none", ms=9, mfc="none", mec="0.55", label="cell without valid time"))
    return handles


# =============================================================================
# Foundation H5 helpers (numpy / pandas, one row per jet)
# =============================================================================
def cluster_time_features(clusters: dict, t_cuts=(5.0, 10.0)) -> dict:
    """Per-jet timing features from the ``clusters`` group (``rawE`` [GeV, EM scale], ``time`` [ns], ``valid``):
    EM-energy-weighted mean and RMS of the cluster times and the energy fraction in clusters with abs(t) > cut.
    Clusters with ``time`` exactly 0 (a few per cent) have no time measurement and are skipped.
    NaN for jets without a timed cluster of positive energy."""
    timed = clusters["valid"] & (clusters["time"] != 0)
    w = np.where(timed, np.clip(clusters["rawE"], 0, None), 0.0).astype(np.float64)
    t = np.where(timed, clusters["time"], 0.0).astype(np.float64)
    sw = w.sum(axis=1)
    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(sw > 0, (w * t).sum(axis=1) / sw, np.nan)
        out["clus_t_mean"] = mean
        out["clus_t_rms"] = np.sqrt(np.clip((w * t * t).sum(axis=1) / sw - mean ** 2, 0, None))
        for cut in t_cuts:
            out[f"clus_efrac_t{cut:g}"] = np.where(sw > 0, (w * (np.abs(t) > cut)).sum(axis=1) / sw, np.nan)
    return out


def vertex_features(vertices: dict) -> dict:
    """Per-jet track-vertex features from the ``vertices`` group (``jetSumPtFrac``, ``isPV0``, ``valid``):
    the jet's track-pT fraction at PV0 (0 if PV0 is not among the stored vertices) and the largest fraction at a
    single other vertex (0 if there is none)."""
    frac = np.where(vertices["valid"], vertices["jetSumPtFrac"], 0.0).astype(np.float64)
    is_pv0 = vertices["valid"] & (vertices["isPV0"] == 1)
    return {"vtx_pv0_frac": np.where(is_pv0, frac, 0.0).sum(axis=1),
            "vtx_other_max_frac": np.where(vertices["valid"] & ~is_pv0, frac, 0.0).max(axis=1)}


# =============================================================================
# Statistics and plotting
# =============================================================================
def binned_response(x, response, bins, tail_cut: float | None = None, min_count: int = 20) -> dict:
    """``common.binned_stats`` (median, q16, q84, resolution and their uncertainties ``median_err``,
    ``resolution_err``) plus, if ``tail_cut`` is given, the fraction of entries above it (``tail``, ``tail_err``)."""
    s = C.binned_stats(x, response, bins, min_count=min_count)
    if tail_cut is not None:
        x, r = np.asarray(x, dtype=float), np.asarray(response, dtype=float)
        which = np.digitize(x, bins) - 1
        tail = np.full(len(bins) - 1, np.nan)
        for b in range(len(bins) - 1):
            rb = r[(which == b) & np.isfinite(r)]
            if len(rb) >= min_count:
                tail[b] = np.mean(rb > tail_cut)
        s["tail"] = tail
        s["tail_err"] = np.sqrt(tail * (1 - tail) / np.maximum(s["n"], 1))
    return s


def _weighted_quantiles(values, weights, quantiles):
    """Quantiles (in [0, 1]) of ``values`` with non-negative ``weights`` (midpoint interpolation)."""
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cdf = (np.cumsum(w) - 0.5 * w) / w.sum()
    return np.interp(quantiles, cdf, v)


def matched_reference(x, pt, ref_pt, ref_response, bins, pt_bins, tail_cut: float, min_count: int = 20) -> dict:
    """Reference values for ``binned_response(x, ...)`` from *other* jets with the same pT spectrum.

    For every bin of ``x`` (e.g. the pT ratio of the overlapping pile-up jet), the reference jets (e.g. isolated
    HS jets, with truth pT ``ref_pt`` and response ``ref_response``) are reweighted, in bins ``pt_bins`` of truth pT,
    to the truth-pT distribution ``pt`` of the jets in that bin. Returns per-bin ``median``, ``resolution`` and
    ``tail`` (fraction above ``tail_cut``) of the reweighted reference (NaN for bins with < ``min_count`` jets).
    Needed whenever ``x`` is correlated with pT: the resolution depends strongly on pT.
    """
    x, pt = np.asarray(x, dtype=float), np.asarray(pt, dtype=float)
    ref_pt, ref_r = np.asarray(ref_pt, dtype=float), np.asarray(ref_response, dtype=float)
    ref_bin = np.digitize(ref_pt, pt_bins) - 1
    inside = (ref_bin >= 0) & (ref_bin < len(pt_bins) - 1)
    n_ref = np.bincount(ref_bin[inside], minlength=len(pt_bins) - 1)
    which = np.digitize(x, bins) - 1
    out = {k: np.full(len(bins) - 1, np.nan) for k in ("median", "resolution", "tail")}
    for b in range(len(bins) - 1):
        in_bin = which == b
        if in_bin.sum() < min_count:
            continue
        n_target = np.histogram(pt[in_bin], pt_bins)[0]
        w = np.zeros(len(ref_pt))
        w[inside] = n_target[ref_bin[inside]] / np.maximum(n_ref[ref_bin[inside]], 1)
        if w.sum() <= 0:
            continue
        q16, q50, q84 = _weighted_quantiles(ref_r, w, [0.16, 0.5, 0.84])
        out["median"][b], out["resolution"][b] = q50, (q84 - q16) / 2 / q50
        out["tail"][b] = np.sum(w * (ref_r > tail_cut)) / w.sum()
    return out


def errorbar_binned(ax, stats: dict, bins, key: str = "median", logx: bool = False, shift: float = 0.0, **kw):
    """Plot ``stats[key]`` (from ``binned_response``) vs the bin centres, with the bin width as x error bar.
    ``shift`` moves the markers by a fraction of the bin width so that several series do not hide each other."""
    bins = np.asarray(bins, dtype=float)
    lo, hi = bins[:-1], bins[1:]
    if logx:
        x = np.sqrt(lo * hi) * (hi / lo) ** shift
    else:
        x = 0.5 * (lo + hi) + shift * (hi - lo)
    y = stats[key]
    yerr = stats.get(key + "_err")
    kw = {"fmt": "o", "ms": 6, "capsize": 0, "lw": 1.5, **kw}
    return ax.errorbar(x, y, xerr=[x - lo, hi - x], yerr=yerr, **kw)


def step_hist(ax, values, bins, weights=None, density: bool = True, **kw):
    """Step histogram (lw 2), normalised to unit area inside ``bins`` if ``density``. Returns the bin contents."""
    values = np.asarray(values, dtype=float)
    ok = np.isfinite(values)
    w = None if weights is None else np.asarray(weights, dtype=float)[ok]
    h, edges = np.histogram(values[ok], bins=bins, weights=w)
    h = h.astype(float)
    if density and h.sum() > 0:
        h = h / h.sum() / np.diff(edges)
    ax.stairs(h, edges, lw=2, **kw)
    return h


def add_headroom(ax, frac: float = 0.3, ymin: float | None = None):
    """Extend the y axis so that the top ``frac`` of the panel stays free for the ATLAS label and the legend
    (works for linear and log axes, and takes the data of all panels sharing the y axis into account).
    ``ymin`` fixes the lower edge (useful for log-y histograms)."""
    lo, hi = ax.get_ylim()
    lo = lo if ymin is None else ymin
    # top of the plotted data: the automatic limit is rounded up (to a full decade on log axes) by the ATLAS style
    tops = [a.dataLim.y1 for a in ax.get_shared_y_axes().get_siblings(ax)]
    top = max((t for t in tops if np.isfinite(t)), default=hi)
    hi = top if top > lo else hi
    if ax.get_yscale() == "log":
        llo, lhi = np.log10(max(lo, 1e-12)), np.log10(max(hi, 1e-12))
        ax.set_ylim(10 ** llo, 10 ** (llo + (lhi - llo) / (1 - frac)))
    else:
        ax.set_ylim(lo, lo + (hi - lo) / (1 - frac))


def log_ticks(ax, ticks, axis: str = "x"):
    """Log-scale axis with plain-number tick labels (e.g. 20, 50, 100 GeV instead of 10^2)."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

    a = ax.xaxis if axis == "x" else ax.yaxis
    (ax.set_xscale if axis == "x" else ax.set_yscale)("log")
    a.set_major_locator(FixedLocator(ticks))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())
