# MLM reference

Every command, option and main function of MLM, generated from the code by `dev/make_reference.py` (do not edit by hand; `tests/test_reference.py` checks it is current). For explanations and worked examples see [TUTORIAL.md](TUTORIAL.md).

Contents: 1. Command line · 2. Stack spec · 3. Search options (`SearchParams`) · 4. Filters · 5. Python functions

## 1. Command line

`mlm COMMAND ...` (or `python -m MLM COMMAND ...`); `mlm COMMAND --help` prints the same.

| command | what it does |
|---|---|
| `mlm run` | run a stack spec (YAML job file) |
| `mlm export` | write YAML recipes of a run (all, chosen ids, or a filter) |
| `mlm ask` | ask the help assistant (a local language model, via Ollama) |
| `mlm eln` | export structures to an .eln file for electronic lab notebooks |
| `mlm fetch` | download a layer from an OPTIMADE database (mc2d, 2dmatpedia, ...) |
| `mlm find` | filter a run's index.csv |
| `mlm show` | print one recipe and its lineage |
| `mlm write` | rebuild atoms of one structure and write VASP/LAMMPS |
| `mlm check` | rebuild one structure and run the sanity checks |
| `mlm gui` | open the graphical interface in the browser (Voilà) |

### mlm run

| argument | meaning | default |
|---|---|---|
| `spec` | stack spec: the YAML job file (see examples/*.yaml) |  |
| `--base-dir` | directory relative paths in the spec start from (default: cwd) |  |
| `--dry-run` | show the planned work without searching |  |
| `--quiet` | no progress messages |  |
| `--workers` | parallel processes for the searches of a step (0 = all cores) | `1` |
| `--resume` | continue an interrupted run in the same output_dir |  |
| `--index-format {csv,sqlite}` | index file format (sqlite for very large runs: recipes kept in index.sqlite) | `csv` |
| `--yaml-files` | with --index-format sqlite: also write one YAML file per candidate |  |

### mlm export

| argument | meaning | default |
|---|---|---|
| `run_dir` | run directory (made by mlm run / build_stack) |  |
| `ids ...` | structure ids (default: every structure matching the filters) |  |
| `--n-layers` | only structures with this many layers |  |
| `--max-atoms` | only structures with at most this many atoms |  |
| `--passed {yes,no}` | only structures that passed / failed the filters |  |
| `--out` | directory (default: <run_dir>/yamls) |  |

### mlm ask

| argument | meaning | default |
|---|---|---|
| `question ...` | your question, in plain words |  |
| `--model` | Ollama model (default qwen2.5:3b) | `qwen2.5:3b` |
| `--host` | Ollama server | `http://localhost:11434` |
| `--k` | documentation sections given to the model (default 5) | `5` |
| `--show-sources` | also list the sections given to the model |  |
| `--sources-only` | only list the documentation sections that match (no model needed) |  |

### mlm eln

| argument | meaning | default |
|---|---|---|
| `run_dir` | run directory (made by mlm run / build_stack) |  |
| `ids ...` | structure ids (default: the smallest that match the filters) |  |
| `--out` | archive to write (.eln) |  |
| `--n-layers` | only structures with this many layers |  |
| `--max-atoms` | only structures with at most this many atoms |  |
| `--limit` | most structures exported when filtering (default 50) | `50` |
| `--gap` | interlayer gap in Å (default 3) | `3.0` |
| `--vacuum` | vacuum along c in Å (default 20) | `20.0` |
| `--lammps` | also include LAMMPS data files |  |
| `--author` | author of the entries, e.g. "A. Researcher" |  |
| `--orcid` | the author's ORCID, e.g. 0000-0002-1825-0097 |  |
| `--affiliation` | the author's organisation |  |
| `--license` | licence URL, e.g. https://creativecommons.org/licenses/by/4.0/ |  |

### mlm fetch

| argument | meaning | default |
|---|---|---|
| `provider` | mc2d, 2dmatpedia, or an OPTIMADE base URL |  |
| `--formula` | reduced formula, e.g. MoS2, BN, C |  |
| `--filter` | an OPTIMADE filter, e.g. 'elements HAS ALL "Mo","S"' |  |
| `--id` | one entry by its id (instead of a search) |  |
| `--limit` | most entries listed (default 20) | `20` |
| `--list` | only list what matches |  |
| `--pick` | which listed entry to write (default 0) |  |
| `--out` | POSCAR to write |  |
| `--vacuum` | total vacuum along c in Å (default: as stored) |  |

### mlm find

| argument | meaning | default |
|---|---|---|
| `run_dir` | run directory (made by mlm run / build_stack) |  |
| `--n-layers` | only structures with this many layers |  |
| `--max-cumulative-residual` | largest cumulative residual (Å) |  |
| `--angle` | angle between the cell vectors (deg) |  |
| `--material` | 'bto' = only bto; 'pto,sto' = exact stacking order |  |
| `--passed {yes,no}` | only candidates that passed / failed the filters |  |
| `--max-cell-area` | largest cell area (Å²) |  |
| `--max-atoms` | atoms in the cell |  |
| `--sort {n_atoms,cell_area,residual,cumulative_residual,max_layer_residual,max_strain,twist,id}` | sort by this column (default: cumulative_residual) |  |
| `--descending` | with --sort: largest first |  |
| `--max-strain` | largest principal strain of any layer, in percent |  |
| `--limit` | max rows to print (default 50) | `50` |

### mlm show

| argument | meaning | default |
|---|---|---|
| `run_dir` | run directory (made by mlm run / build_stack) |  |
| `id` | structure id (from mlm find) |  |

### mlm write

| argument | meaning | default |
|---|---|---|
| `run_dir` | run directory (made by mlm run / build_stack) |  |
| `id` | structure id (from mlm find) |  |
| `--fmt {lammps,vasp}` | file format (default vasp) | `vasp` |
| `--out` | file to write (default: <run_dir>/structures/<id>.vasp, or .data for LAMMPS) |  |
| `--gap` | interlayer gap in Å (default 3) | `3.0` |
| `--vacuum` | vacuum along c in Å (default 50) | `50.0` |

### mlm check

| argument | meaning | default |
|---|---|---|
| `run_dir` | run directory (made by mlm run / build_stack) |  |
| `id` | structure id (from mlm find) |  |
| `--gap` | interlayer gap in Å (default 3) | `3.0` |
| `--vacuum` | vacuum along c in Å (default 50) | `50.0` |

### mlm gui

| argument | meaning | default |
|---|---|---|
| `--port` | port of the local web server (default: Voila's, 8866) |  |
| `--no-browser` | only start the server |  |

## 2. Stack spec (YAML job file)

Stack spec: the YAML *input* that describes one N-layer search job.

The Python API (``MLM.search.build_stack``) is the engine; this module is a thin
loader on top of it, and the spec file is the reproducible record of a job::

    name: bto_trilayer_demo
    output_dir: runs/bto_trilayer_demo
    layers:
      - {poscar: moire_structures/bto/bto_1-layer.vasp, material: bto}
      - {poscar: moire_structures/bto/bto_1-layer.vasp, material: bto}
      - {poscar: moire_structures/bto/bto_1-layer.vasp, material: bto}
      # optional per layer: strain: 1.0   (max strain in percent; see MLM.strain)
      #                     young: 150.0, poisson: 0.3   (elastic constants: 2D Young's modulus
      #                     in N/m and Poisson ratio; they decide how strain is shared and give
      #                     each structure its strain energy, meV/Å²)
    search:
      default: {degmin: 1.0, degmax: 45.0, degstep: 0.01, dtol: 5.0e-4,
                nmin: -10, nmax: 10, goodangles: [90.0]}
      rounds:                       # overrides per round of the tree
        2: {nmin: -40, nmax: 40}
      interfaces:                   # optional: overrides per twist, k = layer k | layer k+1
        2: {degmin: 30.0, degmax: 40.0}
    filters:
      max_residual: 1.0e-3
      max_cumulative_residual: null
    max_atoms: 5000                 # optional: atom budget of the final stack (see build_stack)
    symmetry: flip+mirror           # optional: one stack per flipped/mirrored set (identical layers)

Relative paths (``poscar`` entries and ``output_dir``) are resolved against
``base_dir`` (default: the current working directory), so the example above is
meant to be run from the repository root. The POSCAR paths are stored in the
structure recipes exactly as written in the spec.

Keys: top level `filters`, `layers`, `max_atoms`, `name`, `output_dir`, `search`, `symmetry`; each layer `material`, `poisson`, `poscar`, `strain`, `young`; `search` `default`, `interfaces`, `rounds`. `search.default`, `rounds` and `interfaces` take the options of `SearchParams` (§3), `filters` those of `Filters` (§4).

## 3. Search options: `SearchParams`

`MLM.search.SearchParams`

| option | default |
|---|---|
| `degmin` | `1.0` |
| `degmax` | `45.0` |
| `degstep` | `0.01` |
| `dtol` | `0.0005` |
| `nmin` | `-10` |
| `nmax` | `10` |
| `goodangles` | `(90.0,)` |
| `dedupe` | `True` |
| `keep_supercells` | `False` |
| `angle_cluster_tol` | `None` |
| `strain_mode` | `'isotropic'` |
| `strain_residual_tol` | `1e-06` |
| `scanner` | `'fast'` |
| `merge_equivalent_twists` | `'none'` |
| `include_axes` | `False` |
| `max_matches_per_angle` | `'auto'` |
| `n_step` | `None` |
| `n_limit` | `None` |
| `max_cell_area` | `None` |
| `twists` | `None` |
| `algebraic` | `None` |
| `refine` | `None` |

Parameters of one pairwise search (one call of ``match.run_and_filter``).

The first seven fields are passed straight to ``run_and_filter``:

- ``degmin``, ``degmax``, ``degstep`` — twist sweep in degrees (``degmax`` excluded,
  as in ``np.arange``). The twist is the rotation of the upper block's bottom layer
  relative to the lower block's **top** layer (the layer directly below it); see
  :meth:`window_for` for how this becomes the absolute angle ``match.run`` sweeps.
- ``dtol`` — tolerance on the *fractional* coordinates of a match (``match.scan``'s
  ``tol``); the Å residual of each match is reported separately as ``delvec``.
- ``nmin``, ``nmax`` — range of integer coefficients searched on the lower lattice.
- ``goodangles`` — target angles (deg) between the two moiré vectors.

The remaining fields control how the raw matches are post-processed here:

- ``dedupe`` — merge matches that describe the same cell (see :func:`deduplicate`).
- ``keep_supercells`` — keep non-minimal cells (integer multiples) found at the
  same twist. ``False`` keeps only the smallest cell, like the notebooks did.
- ``angle_cluster_tol`` — matches with the same lattice at twists closer than this
  (deg) are the same structure seen at neighbouring grid angles; only the
  lowest-residual one is kept. ``None`` → ``1.5 * degstep``.
- ``strain_mode`` — which strain tensors are allowed when a layer has a strain limit
  (see :mod:`MLM.strain`): ``"isotropic"`` (default; ε = e·I), ``"axial"``
  (ε = diag(e_xx, e_yy)) or ``"full"`` (any symmetric ε). Ignored without strain.
- ``scanner`` — ``"fast"`` (default): :mod:`MLM.fastscan`, a vectorised version of
  ``match.run`` that returns identical matches 10–70× faster; ``"match"``: call
  ``match.run_and_filter`` itself (the reference implementation).
- ``include_axes`` — also try lattice points with a zero coefficient (``n = (k, 0)``),
  which ``match.scan`` skips (``"fast"`` scanner only).
- ``max_matches_per_angle`` — ``"auto"`` (default): 25 like ``match.scan`` for rigid
  searches, :data:`STRAINED_MATCHES_PER_ANGLE` (200) for strained ones; or an integer,
  or ``None`` for unlimited (``"fast"`` scanner only). With strain ε *any* cell larger
  than about a/ε can be matched, so the list per angle grows without bound with the n
  range; 25 would crowd out the longer, less strained cells, unlimited explodes in
  later rounds (PTO/STO/PTO round 2: 1.5 s with 200, ~2 min unlimited). In round 1,
  200 finds every cell at 1 %/1 % limits and ~80 % at 2 %/2 %.
- ``merge_equivalent_twists`` — ``"none"`` (default), ``"rotation"`` or
  ``"rotation+mirror"``: treat twists related by the upper layer's lattice symmetry
  as one structure (see :func:`merge_equivalent_twists`).
- ``strain_residual_tol`` — Å; a strained cell is accepted only if straining closes
  it to within this (the point of straining is a perfect match). Mainly matters for
  ``isotropic``/``axial``, which cannot fix a mismatch in cell *shape*.

Adaptive range, budget and exact twists (``"fast"`` scanner only; see
:func:`find_candidates`):

- ``n_step``, ``n_limit`` — grow the n range per search instead of using one fixed
  box. Start with ``nmin``/``nmax``, then add shells of width ``n_step`` (only the new
  points are scanned) until the stop rule holds, never beyond ``|n| <= n_limit``.
  Without a budget the search stops once the smallest cell is certain (nothing outside
  the scanned box can be smaller); with ``max_cell_area`` the range is sized so that
  every cell within the budget is found. Both must be given together.
- ``max_cell_area`` — Å²; cells larger than this are not candidates. A bound on the
  final stack is valid in every round, because the final cell is a supercell of every
  block below it (``build_stack(max_atoms=...)`` sets it from an atom budget).
- ``twists`` — test exactly these twists (deg, relative to the lower block's top
  layer, within ``[degmin, degmax)``) instead of the grid ``degmin:degstep:degmax``;
  e.g. the exact commensurate twists of :mod:`MLM.commensurate`. Use a tight ``dtol``
  (1e-6) with exact twists: true matches are then exact, chance near-matches are not.
- ``algebraic`` — with exact ``twists``, two rigid blocks of the same hexagonal or square
  layer are searched by integer norms (:mod:`MLM.exact_scan`: the same matches, without
  testing every lattice point at every twist). ``None`` (default): wherever that applies,
  else the numerical scan; ``False``: always the numerical scan; ``True``: required.
- ``refine`` — on a twist grid, scan a coarse subset of it first and then only the fine
  angles that can match (:func:`MLM.fastscan.scan_points_refined`: the same rows as
  scanning every angle, provably). ``None`` (default): rigid searches on a grid (up to
  ~6x faster; strained searches gain nothing); ``False``: never.

>>> SearchParams(degmin=22.0, degmax=23.0, nmin=-10, nmax=10, goodangles=(90.0,))
SearchParams(degmin=22.0, degmax=23.0, degstep=0.01, dtol=0.0005, nmin=-10, nmax=10, ...)

## 4. Filters: `Filters`

`MLM.search.Filters`

| option | default |
|---|---|
| `max_residual` | `None` |
| `max_cumulative_residual` | `None` |
| `max_layer_residual` | `None` |
| `max_length_mismatch` | `None` |
| `max_strain_energy` | `None` |

Thresholds deciding which candidates move on to the next round.

Filters never delete anything: rejected candidates are still written to YAML
and appear in ``index.csv`` with ``passed_filter = False``.

- ``max_residual`` — max ``residual`` (Å) of the combination step itself.
- ``max_cumulative_residual`` — max ``cumulative_residual`` (Å).
- ``max_layer_residual`` — max of ``layer_residuals`` (Å): the cell's true error
  against every layer. Unlike ``cumulative_residual`` it sees errors that grow when
  an imperfect cell is multiplied up in later rounds (important for heterostructures).
- ``max_length_mismatch`` — max | |a1| − |a2| | (Å); the notebooks used 0.1 to keep
  cells with equal-length vectors. ``None`` disables it.
- ``max_strain_energy`` — meV/Å²; only applied where elastic constants are known.

>>> Filters(max_residual=1e-3).passes(candidate)   # doctest: +SKIP
True

## 5. Python functions

### `MLM.structure`

#### `class MoireStructure`

Metadata recipe for one commensurate (multi)layer cell.

Construct roots with :meth:`from_poscar` and read saved records with
:meth:`from_yaml`. Records of level >= 1 are produced by
``MLM.search.search_pair``. If ``id`` is left empty it is generated from the
content (see :meth:`make_id`).

Attributes mirror the YAML keys; see ``docs/DESIGN.md`` §5 for their meaning.

### `MLM.search`

#### `class SearchSchedule`

Search parameters: a ``default``, overrides per round, and overrides per interface.

Overrides are applied in this order (later wins):

1. ``default``
2. ``rounds[r]`` — e.g. a larger n range for rounds >= 2, where the lower "lattice"
   is a moiré cell;
3. ``interfaces[k]`` — settings for the twist between layer k and layer k+1
   (1-based), typically the angle window ``degmin``/``degmax``.

>>> schedule = SearchSchedule(SearchParams(nmin=-10, nmax=10), {2: {"nmin": -40, "nmax": 40}},
...                           interfaces={2: {"degmin": 36.0, "degmax": 38.0}})
>>> schedule.params_for_round(1).nmax, schedule.params_for_round(2).nmax
(10, 40)
>>> p = schedule.params_for_round(2, interface=2)
>>> p.nmax, p.degmin, p.degmax
(40, 36.0, 38.0)

#### `build_stack(layers: 'Sequence[MoireStructure]', schedule: 'Optional[SearchSchedule]' = None, filters: 'Optional[Filters]' = None, run_dir: 'PathLike' = 'runs/stack', dry_run: 'bool' = False, max_candidates: 'Optional[int]' = None, search_dirs: 'Sequence[PathLike]' = (), spec: 'Optional[dict[str, Any]]' = None, log: 'Optional[Callable[[str], None]]' = <built-in function print>, strain_limits: 'Optional[Sequence[float]]' = None, workers: 'Optional[int]' = 1, resume: 'bool' = False, should_stop: 'Optional[Callable[[], bool]]' = None, progress_callback: 'Optional[Callable[[dict[str, Any]], None]]' = None, index_format: 'str' = 'csv', elastic: 'Optional[Sequence[Any]]' = None, max_atoms: 'Optional[int]' = None, yaml_files: 'Optional[bool]' = None, symmetry: 'str' = 'none') -> 'StackResult'`

Build every commensurate N-layer cell by a tournament-tree reduction.

``layers`` are level-0 records in stacking order (bottom first). Round 1
pairs adjacent layers (1,2), (3,4), …; later rounds pair adjacent blocks,
using each block's moiré cell as the effective lattice; an odd leftover is
carried forward. *Every* candidate that passes ``filters`` goes on to the next
round (no top-K cap), and every candidate — rejected ones included — is
written to ``<run_dir>/yamls`` and listed in ``<run_dir>/index.csv``.

- ``dry_run=True`` returns the plan and the number of searches known up front
  without searching or writing anything.
- ``max_candidates`` is a deliberately unimplemented hook for a future top-K
  cap (DESIGN.md §10); passing a value raises ``NotImplementedError``.
- ``spec`` is written as ``stack_spec.yaml``; by default one is generated from
  the arguments. Pass ``spec={}`` to skip writing it.
- ``search_dirs``: directories in which relative layer-file paths of the recipes are looked
  for (besides the current directory), e.g. the repository root when running from ``dev/``.
- ``log``: where progress messages go (default ``print``; ``None`` for silence).
- ``strain_limits``: maximum strain of each layer in **percent** (one value per
  layer, 0 = rigid; default: all rigid). A layer is strained only in the first
  search it takes part in, i.e. while it is still a single layer; blocks built in
  earlier rounds stay rigid. The strain mode comes from the search parameters.
- ``workers``: processes for the searches of one step (they are independent);
  ``None`` or 0 = all CPU cores. Results are identical to ``workers=1``. Works in
  notebooks; in a script, call ``build_stack`` under ``if __name__ == "__main__":``.
- ``resume=True`` continues an interrupted run in ``run_dir``: steps recorded in
  ``progress.yaml`` are not searched again. Refused if the job changed.
- ``should_stop``: called before every search; returning True stops the run cleanly
  (finished steps are kept, ``status = "stopped"``; resume later).
- ``progress_callback``: called after every search with
  ``{"round", "step", "done", "total"}``.
- ``elastic``: optional per-layer elastic constants (:class:`~MLM.strain.Elastic`,
  a dict ``{"young": N/m, "poisson": ν}``, or ``None``). With constants for both layers
  of a strained pair the strain is shared to minimise elastic energy, and every
  structure whose layers all have constants gets ``strain_energy`` (meV/Å²).
- ``index_format``: ``"csv"`` (default, human-readable; one YAML file per candidate) or
  ``"sqlite"`` (for very large runs: index and recipes are written to ``index.sqlite``
  as the run goes, ``find`` filters in SQL, and ``final`` is read from disk when used).
- ``yaml_files``: also write one YAML file per candidate; default True for csv, False for
  sqlite (:func:`~MLM.index.export_recipes` writes them later for chosen structures).
- ``symmetry``: ``"none"`` (default), ``"flip"`` or ``"flip+mirror"``: keep one stack of
  each set of stacks that are the same structure turned upside down (and mirrored), and
  search only what such a stack needs (:mod:`MLM.stack_symmetry`; ~4x less work for five
  layers). For identical, rigid layers of a square or hexagonal lattice that are
  themselves symmetric under these operations (graphene, hBN, MoS₂, ...), with the same
  search parameters at every interface.
- ``max_atoms``: atom budget of the final stack. It becomes ``max_cell_area`` = budget /
  (atoms per Å² of all layers, :func:`stack_atoms_per_area`) in every round, which is valid
  because the final cell is a supercell of every block below it. With ``n_step`` set, every
  search then sizes its n range to find every cell within the budget. Exact for rigid
  stacks; a strained layer changes the atom count by about its strain.
- Writes ``run_info.yaml`` (versions, git commit, timings; see :mod:`MLM.runinfo`).

>>> root = MoireStructure.from_poscar("moire_structures/bto/bto_1-layer.vasp", "bto")
>>> later = {2: {"degmin": 36.5, "degmax": 37.5, "nmin": -40, "nmax": 40}}
>>> schedule = SearchSchedule(SearchParams(degmin=22, degmax=23), later)
>>> result = build_stack([root] * 3, schedule, Filters(max_residual=1e-3), run_dir="runs/demo")   # doctest: +SKIP
>>> print(result.summary())                                                                     # doctest: +SKIP

#### `find_candidates(lower: 'MoireStructure', upper: 'MoireStructure', params: 'SearchParams', search_dirs: 'Sequence[PathLike]' = (), strain_limits: 'tuple[float, float]' = (0.0, 0.0), layer_elastic: 'Optional[Sequence[Optional[Elastic]]]' = None, twist_window: 'Optional[tuple[float, float]]' = None) -> 'list[MoireStructure]'`

All commensurate cells of ``lower`` + twisted ``upper`` (no residual filters).

The only selection applied is the good-angle match inside
``match.run_and_filter`` (plus de-duplication if ``params.dedupe``).

``strain_limits`` = (lower, upper) maximum strain in **percent** (0 = rigid). Only
level-0 layers can be strained (blocks built in earlier rounds stay rigid). With a
limit, the scan tolerance is widened so that near-coincidences needing up to that
strain are found, and each is then strained to an exact match (:func:`strain_cells`).

``layer_elastic``: optional :class:`~MLM.strain.Elastic` constants, one per layer of the
combined stack (lower's layers, then upper's). They make the strain sharing minimise
the elastic energy and fill in ``strain_energy`` (meV/Å²).

``twist_window`` = (low, high): test only the twists in it (fast scanner; used by the
flip/mirror pruning of :mod:`MLM.stack_symmetry`).

>>> root = MoireStructure.from_poscar("moire_structures/bto/bto_1-layer.vasp", "bto")
>>> params = SearchParams(degmin=22.0, degmax=23.0, nmin=-10, nmax=10, goodangles=(90.0,))
>>> [round(c.twist, 2) for c in find_candidates(root, root, params)]   # doctest: +SKIP
[22.62]

#### `stack_atoms_per_area(layers: 'Sequence[MoireStructure]', search_dirs: 'Sequence[PathLike]' = ()) -> 'float'`

Atoms per Å² of cell area of the whole (unstrained) stack: the sum over its layers.

>>> root = MoireStructure.from_poscar("moire_structures/graphene/graphene_monolayer.vasp", "graphene")
>>> round(stack_atoms_per_area([root] * 5), 4)
1.8968

### `MLM.spec`

#### `load_stack_spec(path: 'PathLike') -> 'StackSpec'`

Read and validate a stack-spec YAML file (``yaml.safe_load``).

>>> spec = load_stack_spec("examples/bto_trilayer_demo.yaml")   # doctest: +SKIP
>>> spec.schedule.params_for_round(2).nmax                      # doctest: +SKIP
40

#### `run_stack_spec(path: 'PathLike', base_dir: 'Optional[PathLike]' = None, dry_run: 'bool' = False, log: 'Optional[Callable[[str], None]]' = <built-in function print>, workers: 'Optional[int]' = 1, resume: 'bool' = False, index_format: 'str' = 'csv', yaml_files: 'Optional[bool]' = None) -> 'StackResult'`

Load a stack spec and run it with :func:`MLM.search.build_stack`.

The spec file is copied unchanged to ``<run_dir>/stack_spec.yaml``.
``base_dir`` is where relative paths in the spec start from (default: cwd);
e.g. from a notebook in ``dev/`` use ``base_dir=".."``.

>>> result = run_stack_spec("examples/bto_trilayer_demo.yaml", dry_run=True)   # doctest: +SKIP

### `MLM.index`

#### `load_index(run_dir: 'PathLike') -> 'pd.DataFrame'`

Read ``<run_dir>/index.csv`` as a pandas DataFrame.

>>> table = load_index("runs/bto_trilayer_demo")      # doctest: +SKIP
>>> table[["id", "n_layers", "twist", "cumulative_residual"]].head()   # doctest: +SKIP

#### `find(run_dir: 'PathLike', n_layers: 'Optional[int]' = None, max_cumulative_residual: 'Optional[float]' = None, angle_between_vectors: 'Optional[float]' = None, material: 'Union[str, Sequence[str], None]' = None, passed_filter: 'Optional[bool]' = None, max_residual: 'Optional[float]' = None, max_layer_residual: 'Optional[float]' = None, max_cell_area: 'Optional[float]' = None, max_atoms: 'Optional[int]' = None, twist_range: 'Optional[tuple[float, float]]' = None, max_strain: 'Optional[float]' = None, max_strain_energy: 'Optional[float]' = None, angle_tol: 'float' = 0.001) -> 'pd.DataFrame'`

Filter the index table; every argument left as ``None`` is ignored.

- ``material="bto"`` keeps structures made only of bto; a list such as
  ``["pto", "sto"]`` must match the stacking order exactly.
- ``angle_between_vectors`` matches within ``angle_tol`` degrees.
- ``twist_range=(lo, hi)`` keeps rows with ``lo <= twist <= hi``.
- ``max_atoms``: atoms in the cell (rows of old indexes without ``n_atoms`` are dropped).
- ``max_strain`` (percent): largest absolute principal strain of any layer.
- ``max_strain_energy`` (meV/Å²): rows without a known energy are dropped.

Results are sorted by ``cumulative_residual`` (best first).

>>> find("runs/bto_trilayer_demo", n_layers=3, max_cumulative_residual=1e-3)   # doctest: +SKIP

#### `get(run_dir: 'PathLike', structure_id: 'str') -> 'MoireStructure'`

Load one structure by id (from ``index.sqlite``'s recipes, or the YAML file the index names).

>>> trilayer = get("runs/bto_trilayer_demo", "bto_3_22.62_36.87_015688")   # doctest: +SKIP

#### `get_many(run_dir: 'PathLike', structure_ids: 'Sequence[str]') -> 'list[MoireStructure]'`

:func:`get` for many ids, in the given order (a few queries instead of one per id
for SQLite runs that keep their recipes in ``index.sqlite``).

#### `lineage(run_dir: 'PathLike', structure_id: 'str') -> 'LineageNode'`

The tree of ancestors of ``structure_id`` back to the level-0 roots.

>>> print(lineage("runs/bto_trilayer_demo", trilayer_id))   # doctest: +SKIP
bto_3_22.62_36.87_015688  (3 layers)  twist=36.8700  residual=1.33e-04
    bto_2_22.62_1fdb6f  (2 layers)  twist=22.6200  residual=3.39e-05
        bto_1_406932  (1 layer)
        bto_1_406932  (1 layer)
    bto_1_406932  (1 layer)

#### `export_recipes(run_dir: 'PathLike', structure_ids: 'Optional[Sequence[str]]' = None, directory: 'Optional[PathLike]' = None) -> 'list[Path]'`

Write the YAML recipes of ``structure_ids`` (default: every structure of the run) to
``directory`` (default ``<run_dir>/yamls``) and return their paths.

For SQLite runs that keep their recipes in ``index.sqlite``: YAML files on demand.

>>> export_recipes("runs/graphene_80k", find("runs/graphene_80k", max_atoms=1000)["id"])  # doctest: +SKIP

#### `rebuild_index(run_dir: 'PathLike', passed_filter: 'bool' = True) -> 'Path'`

Regenerate ``index.csv`` from the YAML files alone.

Useful if the index was deleted or YAMLs were copied in by hand. The YAML files
do not know which round produced them or whether they passed the run's filters,
so ``round`` is set to the record's tree depth and ``passed_filter`` to the given value.

>>> rebuild_index("runs/bto_trilayer_demo")   # doctest: +SKIP

### `MLM.build`

#### `write_structure(run_dir: 'PathLike', structure_id: 'str', fmt: 'str' = 'vasp', out: 'Optional[PathLike]' = None, interlayer_gap: 'float' = 3.0, vacuum: 'float' = 50.0, search_dirs: 'Optional[Sequence[PathLike]]' = None, shifts: 'Optional[Sequence[Optional[Sequence[float]]]]' = None, poisson_ratios: 'Optional[Sequence[Optional[float]]]' = None, check: 'bool' = True) -> 'Path'`

Rebuild the atoms of ``structure_id`` from its recipe and write a file.

``fmt`` is ``"vasp"`` (POSCAR, Cartesian, via ASE) or ``"lammps"`` (LAMMPS data
file, ``atom_style atomic``). ``out`` defaults to
``<run_dir>/structures/<id>.vasp`` (or ``.data``). ``shifts`` and
``poisson_ratios`` as in :func:`build_atoms`. With ``check=True`` (default) the
atoms are checked first (:func:`MLM.checks.check_built`) and a ``RuntimeWarning``
describes any failed check; :func:`check_structure` returns the full report.

>>> write_structure("runs/bto_trilayer_demo", trilayer_id, fmt="lammps")   # doctest: +SKIP
PosixPath('runs/bto_trilayer_demo/structures/bto_3_22.62_36.87_015688.data')

#### `check_structure(run_dir: 'PathLike', structure_id: 'str', interlayer_gap: 'float' = 3.0, vacuum: 'float' = 50.0, search_dirs: 'Optional[Sequence[PathLike]]' = None, shifts: 'Optional[Sequence[Optional[Sequence[float]]]]' = None, poisson_ratios: 'Optional[Sequence[Optional[float]]]' = None)`

Build a structure exactly as :func:`write_structure` would and return its
:class:`MLM.checks.CheckReport` (including the space group, if spglib is installed).

>>> print(check_structure("runs/bto_trilayer_demo", trilayer_id))   # doctest: +SKIP

#### `build_atoms(record: 'MoireStructure', rotations: 'Optional[Sequence[float]]' = None, interlayer_gap: 'float' = 3.0, vacuum: 'float' = 50.0, fold_tolerance: 'Optional[float]' = None, search_dirs: 'Sequence[PathLike]' = (), shifts: 'Optional[Sequence[Optional[Sequence[float]]]]' = None, poisson_ratios: 'Optional[Sequence[Optional[float]]]' = None) -> 'BuiltStructure'`

Atoms of ``record``'s moiré cell.

- ``rotations``: absolute rotation of each layer; defaults to the stored
  ``record.layer_rotations`` (``write_structure`` passes the lineage-derived ones).
- ``interlayer_gap``: Å between the highest atom of a layer and the lowest
  *possible* position of the next (the notebook rule: ``z += gap + max(z_below)``).
- ``vacuum``: c = (top − bottom) + ``vacuum`` (notebook: 50 Å).
- ``fold_tolerance``: ``dtol`` for ``select_atoms_fractional``; defaults to the
  cell's worst per-layer residual (the notebooks passed the step's ``delvec``).

- ``shifts``: per layer, an in-plane translation ``(s1, s2)`` in fractional
  coordinates of that layer's own (strained) primitive cell, applied before the
  rotation (``None`` or ``(0, 0)`` = no shift). Stacking registry, e.g. AB stacking of
  hexagonal layers = ``(1/3, 2/3)``. A translation does not change commensurability.
- ``poisson_ratios``: per layer, ν for the thickness response to in-plane strain:
  ε_zz = −ν/(1−ν)·(ε_xx + ε_yy) (thin isotropic film under biaxial in-plane stress),
  applied about the middle of the layer. ``None`` = thickness unchanged.

Each layer is strained by its ``record.layer_strains`` tensor (in its own frame)
before it is rotated, so strained layers fit the cell exactly.

>>> built = build_atoms(get("runs/demo", some_id))   # doctest: +SKIP
>>> built.counts_ok, built.composition                # doctest: +SKIP
(True, {'Ba': 390, 'O': 780, 'Ti': 195})

### `MLM.commensurate`

#### `hexagonal_twists(max_cells: 'float', degmin: 'float' = 0.0, degmax: 'float' = 60.0) -> 'np.ndarray'`

Every twist (deg, in ``[degmin, degmax)``) at which two identical hexagonal layers
share a cell of at most ``max_cells`` primitive cells (per layer), sorted.

Agrees with a 0.001° grid search exactly (138 twists in 0.5–59.5° up to 500 cells per
layer, 274 up to 1000, i.e. 5-layer graphene budgets of 5 000 and 10 000 atoms).

>>> [round(t, 2) for t in hexagonal_twists(13).tolist()]
[21.79, 27.8, 32.2, 38.21]
>>> len(hexagonal_twists(500, 0.5, 59.5)), len(hexagonal_twists(1000, 0.5, 59.5))
(138, 274)

#### `square_twists(max_cells: 'float', degmin: 'float' = 0.0, degmax: 'float' = 90.0) -> 'np.ndarray'`

Every twist (deg, in ``[degmin, degmax)``) at which two identical square layers share
a cell of at most ``max_cells`` primitive cells (per layer), sorted.

>>> [round(t, 2) for t in square_twists(13).tolist()]
[22.62, 36.87, 53.13, 67.38]
>>> len(square_twists(200, 0.5, 89.5))  # = a 0.001° grid search of a BTO bilayer
64

#### `twist_cells(lattice: 'str', max_cells: 'float', degmin: 'float' = 0.0, degmax: 'Optional[float]' = None) -> 'dict[float, int]'`

{twist (deg, 9 decimals): primitive cells per layer of the shared cell} for two
identical ``"hexagonal"`` or ``"square"`` layers, every twist in ``[degmin, degmax)``
(default: up to 60° / 90°) with at most ``max_cells`` cells.

>>> sorted(twist_cells("hexagonal", 13).items())   # 21.79° and 38.21°: 7 cells; 27.80° and 32.20°: 13
[(21.786789298, 7), (27.795772496, 13), (32.204227504, 13), (38.213210702, 7)]

### `MLM.optimade`

#### `search(provider: 'str', formula: 'Optional[str]' = None, filter: 'Optional[str]' = None, limit: 'int' = 20, timeout: 'float' = 60.0) -> 'list[Entry]'`

Structures of ``provider`` matching ``formula`` (any order, e.g. ``"WSe2"``; see
:func:`optimade_formula`) and/or an OPTIMADE ``filter`` (e.g.
``'elements HAS ALL "Mo","S" AND nelements=2'``), at most ``limit``.

#### `get_entry(provider: 'str', entry_id: 'str', timeout: 'float' = 60.0) -> 'Entry'`

One structure by its id.

#### `write_layer(entry: 'Entry', path: 'PathLike', vacuum: 'Optional[float]' = None, exact_lattice: 'bool' = True) -> 'Path'`

Write ``entry`` as an MLM-ready POSCAR (Direct coordinates); the first line says where
it came from. ``exact_lattice``: make a nearly hexagonal/square lattice exact
(:func:`symmetrize`; noted in the first line). Returns the path.

### `MLM.interop`

#### `structure(run_dir: 'PathLike', structure_id: 'str', fmt: 'str' = 'ase', interlayer_gap: 'float' = 3.0, vacuum: 'float' = 50.0, **options: 'Any')`

One record as ``ase.Atoms`` (``fmt="ase"``) or a pymatgen ``Structure`` (``"pymatgen"``).

#### `flow(run_dir: 'PathLike', structure_ids: 'Sequence[str]', maker: 'Any', name: 'str' = 'MLM structures', interlayer_gap: 'float' = 3.0, vacuum: 'float' = 50.0, **options: 'Any')`

A jobflow ``Flow`` with one job of ``maker`` (any atomate2 Maker) per structure; each
job's metadata holds the structure's provenance (MLM id, twists, ...).

### `MLM.eln`

#### `export_eln(run_dir: 'PathLike', structure_ids: 'Sequence[str]', out: 'PathLike', interlayer_gap: 'float' = 3.0, vacuum: 'float' = 20.0, lammps: 'bool' = False, author: 'Optional[str]' = None, orcid: 'Optional[str]' = None, affiliation: 'Optional[str]' = None, license_url: 'Optional[str]' = None, title: 'Optional[str]' = None) -> 'Path'`

Write ``structure_ids`` of ``run_dir`` to the ``.eln`` archive ``out``; returns its path.

Every structure is built and checked (a failed check raises ``ValueError``: fix the gap or
the selection rather than archiving a broken file). ``author`` (and ``orcid``) become the
author of every entry; ``license_url`` (e.g. https://creativecommons.org/licenses/by/4.0/)
the licence of the archive; ``affiliation`` the author's organisation.

### `MLM.assistant`

#### `ask(question: 'str', model: 'str' = 'qwen2.5:3b', host: 'str' = 'http://localhost:11434', k: 'int' = 5, timeout: 'float' = 300.0, root: 'Optional[str]' = None, temperature: 'float' = 0.1) -> 'Answer'`

Answer ``question`` from the documentation with a local model (Ollama).

#### `retrieve(question: 'str', k: 'int' = 5, root: 'Optional[str]' = None) -> 'list[Section]'`

The ``k`` sections that match ``question`` best.
