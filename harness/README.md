# Harness — reproduce the LOSO tables of `proposal-85.md` §4

All files live in this one flat directory on purpose: the scripts'
`sys.path` inserts point at the original lab paths (`/home/hatch/...`),
which do not exist on another machine — that is harmless, because the
script's own directory is already on `sys.path`, so every import
(`core`, `feats85`, `hz1`, `v23_true`, `search2`, `common`, `lab`, ...)
resolves from this folder. Requirements: Python 3 + numpy.

**One path you must set:** `KIT` in `common.py` (and `lab.py`) must point
at your local copy of the kit (`kit-new`), because the practice cases
are loaded from `<KIT>/examples/input` and `<KIT>/examples/reference`.
Edit the `KIT = '...'` line at the top of both files (line 4 in
`common.py`, line 9 in `lab.py`) before running; nothing else needs
changing. The scripts' `sys.path` inserts point at the original lab
paths, which do not exist on another machine — that is harmless.

## What reproduces what

- `strict85.py` — the strict LOSO-9 table (proposal §4.1): H50-alone sanity
  (58 — varian 43-fitur + 6000 iterasi, BUKAN H50 gerbang 54), winner
  HZ-grid-per-fold (88), winner HZ-fixed (88), nested
  weights x lengths (88). Refit per fold: logistic 6000 iters, L2=1.0,
  class weight 5, training stack = the other 8 breakout cases only.
  Label tegas: H50 gerbang terkunci = 54 (9 lipatan ketat, 21 fitur,
  1500 iterasi, Yuko seq 6057/6061); angka 58 di sini adalah varian
  lab-85 lain dan tidak boleh dikutip sebagai H50 gerbang.
- `strict85b.py` — loose LOSO-12 (dead in training, 90) + nested cap test.
- `nested_blend.py` — the lane-4 nested M2-if-quiet + H50 blend (not an H85
  row; kept because the proposal cites it). Note: importing this module
  runs the nested evaluation at import time (~1 min).
- `core.py`, `feats85.py` — shared lab-85 code (43-feature set, blend/picks).
- `common.py`, `features2.py`, `search2.py`, `search3.py`, `model.py`,
  `hz1.py`, `v23_true.py` — lab-better base (data loading, scoring,
  logistic training, hazard internals, true-v23 component).
- `lab.py`, `models.py`, `models_mix2.py` — lane-4 M2 model (only used by
  `nested_blend.py`).

## Verified shas (lab originals)

`strict85.py 6085c35a...`, `strict85b.py ef5d1854...`,
`nested_blend.py e0777012...`, `core.py 14d573b6...`,
`feats85.py e0e14f11...`, `common.py bdedd843...`,
`features2.py 2540c14f...`, `search2.py 318a5b08...`,
`search3.py 57ee63c5...`, `model.py 01f7c9b5...`, `hz1.py abba31de...`,
`v23_true.py e494ba11...`, `lab.py ef4fb262...`, `models.py a976f7d4...`,
`models_mix2.py 3f0e1f36...` (full hashes in the Tincan post).
