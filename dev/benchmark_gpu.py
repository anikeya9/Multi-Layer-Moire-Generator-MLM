"""How much faster is the lattice scan on a GPU (CuPy / CUDA)?

Usage (from the repository root; needs CuPy for your CUDA version, e.g.
``pip install cupy-cuda12x``)::

    python dev/benchmark_gpu.py kernels        # raw throughput of the scan kernel
    python dev/benchmark_gpu.py search         # one large grid search, end to end

The kernel is the core of ``fastscan.scan_points``: for every twist θ and lower lattice
point n, the coordinates s = G⁻¹·R(θ)ᵀ·A·n in the upper lattice and whether both are within
``tol`` of integers. Variants compared, all giving the same matches:

- ``cpu``: NumPy, one process (as ``scan_points``: (T, 2, P) arrays per angle chunk);
- ``gpu-numpy``: the same array code on the GPU with CuPy (float64);
- ``gpu-fused``: one CUDA thread per (θ, n), nothing stored but the matches (float64);
- ``gpu-fp32``: the fused kernel in float32 with a tolerance widened by its rounding error,
  as a pre-filter, every hit then checked in float64 (consumer GPUs run float64 at 1/64 of
  the float32 rate).
"""

from __future__ import annotations

import sys
import time

import numpy as np

try:
    import cupy as cp
except ImportError:  # pragma: no cover
    sys.exit("needs CuPy: pip install cupy-cuda12x (or the build for your CUDA version)")

from MLM import fastscan
from MLM.structure import read_primitive

FUSED = r"""
extern "C" __global__ void scan(const double* M, const double* L, int T, int P, double tol,
                                int* hits, int* n_hits, int max_hits, double relative) {
    long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= (long long)T * P) return;
    int t = index / P, p = index % P;
    double x = L[p], y = L[P + p];
    const double* m = M + 4 * t;
    double s0 = m[0] * x + m[1] * y, s1 = m[2] * x + m[3] * y;
    double limit = tol + relative * sqrt(s0 * s0 + s1 * s1);
    if (fabs(s0 - rint(s0)) < limit && fabs(s1 - rint(s1)) < limit) {
        int slot = atomicAdd(n_hits, 1);
        if (slot < max_hits) { hits[2 * slot] = t; hits[2 * slot + 1] = p; }
    }
}
"""
FUSED32 = FUSED.replace("double", "float").replace("fabs", "fabsf").replace("rint", "rintf").replace("sqrt", "sqrtf")
THREADS = 256


def rotations_T(G: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """G⁻¹·R(θ)ᵀ for every angle, (T, 2, 2) — the matrices of ``scan_points(inverse=True)``."""
    return np.linalg.inv(G) @ fastscan._rotation_stack(angles).transpose(0, 2, 1)


def cpu(G, A, angles, points, tol):
    L = A @ points
    found = 0
    chunk = max(1, min(fastscan.ANGLE_CHUNK, fastscan.CHUNK_ELEMENTS // points.shape[1]))
    for start in range(0, len(angles), chunk):
        s = rotations_T(G, angles[start:start + chunk]) @ L
        f = np.abs(s - np.round(s))
        found += int(((f[:, 0] < tol) & (f[:, 1] < tol)).sum())
    return found


def gpu_numpy(G, A, angles, points, tol):
    L = cp.asarray(A @ points)
    M = cp.asarray(rotations_T(G, angles))
    found = 0
    chunk = max(1, 40_000_000 // points.shape[1])
    for start in range(0, len(angles), chunk):
        s = M[start:start + chunk] @ L
        f = cp.abs(s - cp.rint(s))
        found += int(((f[:, 0] < tol) & (f[:, 1] < tol)).sum())
    return found


_kernels: dict[str, object] = {}


def gpu_hits(G, A, angles, points, tol, single=True, relative=0.0, max_hits=1_000_000):
    """(angle index, point index) of every match (float32 pass widened by its rounding error;
    float64 matches are decided afterwards by the caller)."""
    name = "fp32" if single else "fp64"
    if name not in _kernels:
        _kernels[name] = cp.RawKernel(FUSED32 if single else FUSED, "scan")
    kernel = _kernels[name]
    dtype = cp.float32 if single else cp.float64
    L = cp.asarray(A @ points, dtype=dtype)
    M = cp.asarray(rotations_T(G, angles), dtype=dtype)
    T, P = len(angles), points.shape[1]
    largest = float(np.linalg.norm(np.linalg.inv(G), 2) * np.linalg.norm(A @ points, axis=0).max())
    widen = 4 * np.finfo(np.float32).eps * max(largest, 1.0) * (1 + relative) if single else 0.0
    while True:
        hits = cp.empty(2 * max_hits, dtype=cp.int32)
        n_hits = cp.zeros(1, dtype=cp.int32)
        kernel(((T * P + THREADS - 1) // THREADS,), (THREADS,),
               (M, L, np.int32(T), np.int32(P), dtype(tol + widen), hits, n_hits, np.int32(max_hits),
                dtype(relative)))
        count = int(n_hits.get()[0])
        if count <= max_hits:
            return hits[:2 * count].reshape(-1, 2).get()
        max_hits = 2 * count


def gpu_scan_points(A, G, angles, tol, points, max_per_angle=25, relative_tol=0.0, inverse=True, single=True):
    """``fastscan.scan_points`` with the candidate (angle, point) pairs found on the GPU and the
    rows then built exactly as on the CPU (float64, the same per-angle cap)."""
    all_angles = np.asarray(angles, dtype=float)
    rows: list = []
    if points.shape[1] == 0 or len(all_angles) == 0:
        return rows
    pairs = gpu_hits(G, A, all_angles, points, tol, single, relative_tol)
    if len(pairs) == 0:
        return rows
    pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    firsts = np.flatnonzero(np.r_[True, pairs[1:, 0] != pairs[:-1, 0]])
    G_inverse = np.linalg.inv(G)
    for first, last in zip(firsts, np.r_[firsts[1:], len(pairs)]):
        angle = all_angles[pairs[first, 0]]
        cols = pairs[first:last, 1]
        rotation = fastscan._rotation_stack(np.array([angle]))[0]
        subset = points[:, cols]
        solution = (G_inverse @ rotation.T) @ (A @ subset)
        rounded = np.round(solution)
        fraction = solution - rounded
        limit = tol if not relative_tol else tol + relative_tol * np.linalg.norm(solution, axis=0)
        keep = np.nonzero((np.abs(fraction[0]) < limit) & (np.abs(fraction[1]) < limit))[0]
        if len(keep):
            rows.extend(fastscan._rows_for_angle(angle, A, rotation @ G, subset, solution, rounded, fraction, keep,
                                                 max_per_angle))
    return rows


def gpu_fused(G, A, angles, points, tol, single=False, max_hits=50_000_000):
    name = "fp32" if single else "fp64"
    if name not in _kernels:
        _kernels[name] = cp.RawKernel(FUSED32 if single else FUSED, "scan")
    kernel = _kernels[name]
    dtype = cp.float32 if single else cp.float64
    L = cp.asarray(A @ points, dtype=dtype)
    M = cp.asarray(rotations_T(G, angles), dtype=dtype)
    hits = cp.empty(2 * max_hits, dtype=cp.int32)
    n_hits = cp.zeros(1, dtype=cp.int32)
    T, P = len(angles), points.shape[1]
    if single:  # float32 rounding of s (|s| up to max|s|) can hide up to ~1e-7·|s|: widen, then check in float64
        largest = float(np.linalg.norm(np.linalg.inv(G), 2) * np.linalg.norm(A @ points, axis=0).max())
        tol32 = tol + 4 * np.finfo(np.float32).eps * max(largest, 1.0)
    else:
        tol32 = tol
    total = T * P
    kernel(((total + THREADS - 1) // THREADS,), (THREADS,),
           (M, L, np.int32(T), np.int32(P), dtype(tol32), hits, n_hits, np.int32(max_hits), dtype(0.0)))
    count = int(n_hits.get()[0])
    if count > max_hits:
        raise RuntimeError("more hits than room; raise max_hits")
    if not single:
        return count
    pairs = hits[:2 * count].reshape(-1, 2).get()  # verify the float32 hits in float64
    if len(pairs) == 0:
        return 0
    M64 = rotations_T(G, angles[pairs[:, 0]])
    s = np.einsum("tij,jt->ti", M64, (A @ points)[:, pairs[:, 1]])
    f = np.abs(s - np.round(s))
    return int(((f[:, 0] < tol) & (f[:, 1] < tol)).sum())


def timed(function, *args, repeat=3):
    best, result = float("inf"), None
    for _ in range(repeat):
        cp.cuda.Device().synchronize()
        start = time.perf_counter()
        result = function(*args)
        cp.cuda.Device().synchronize()
        best = min(best, time.perf_counter() - start)
    return best, result


def kernels() -> None:
    graphene = np.array(read_primitive("moire_structures/graphene/graphene_monolayer.vasp")["in_plane"]).T
    pto = np.array(read_primitive("moire_structures/PTO_STO/pto_tetra_monolayer.vasp")["in_plane"]).T
    sto = np.array(read_primitive("moire_structures/PTO_STO/STO_centered_unit_cell_cubic_monolayer.vasp")["in_plane"]).T
    cases = [  # (name, A, G, angles, box, tol)
        ("one exact-twist search (80k budget size)", graphene, graphene, np.linspace(0.5, 59.5, 2206), 20, 1e-6),
        ("graphene grid 0.001°, box 20", graphene, graphene, np.arange(0.5, 59.5, 0.001), 20, 5e-4),
        ("graphene grid 0.001°, box 60", graphene, graphene, np.arange(0.5, 59.5, 0.001), 60, 5e-4),
        ("PTO/STO grid 0.001°, box 60", pto, sto, np.arange(0.0, 90.0, 0.001), 60, 5e-4),
        ("PTO/STO grid 0.0002°, box 120", pto, sto, np.arange(0.0, 45.0, 0.0002), 120, 5e-4),
    ]
    gpu_fused(graphene, graphene, np.linspace(1, 2, 10), fastscan.lattice_points(-3, 3), 1e-3)  # compile
    gpu_fused(graphene, graphene, np.linspace(1, 2, 10), fastscan.lattice_points(-3, 3), 1e-3, True)
    for name, A, G, angles, box, tol in cases:
        points = fastscan.lattice_points(-box, box + 1, True)
        tests = len(angles) * points.shape[1]
        print(f"\n{name}: {len(angles)} angles x {points.shape[1]} points = {tests:.2e} tests")
        results = {}
        variants = (("cpu (1 process)", cpu, ()), ("gpu-numpy fp64", gpu_numpy, ()),
                    ("gpu-fused fp64", gpu_fused, ()), ("gpu-fused fp32 + fp64 check", gpu_fused, (True,)))
        for label, function, args in variants:
            if label.startswith("cpu") and tests > 3e9:
                continue  # too slow for a quick benchmark; scaled from the smaller cases
            repeat = 1 if label.startswith("cpu") else 3
            seconds, found = timed(function, G, A, angles, points, tol, *args, repeat=repeat)
            results[label] = seconds
            print(f"  {label:30s} {seconds:8.3f} s  {tests / seconds:9.2e} tests/s  matches {found}")
        if "cpu (1 process)" in results:
            base = results["cpu (1 process)"]
            print("  speed-up over 1 CPU process: " + ", ".join(f"{k} {base / v:.0f}x" for k, v in results.items()
                                                              if not k.startswith("cpu")))


def use_gpu(single=True):
    """Make every numerical scan of MLM.search run on the GPU (for the end-to-end tests)."""
    from MLM import search

    original = search._scanner

    def scanner(lower, upper, params, angles, tolerance, relative, strained, search_dirs):
        A, G = lower.lattice_vectors.T, upper.lattice_vectors.T
        if params.twists is not None and params.algebraic is not False:
            return original(lower, upper, params, angles, tolerance, relative, strained, search_dirs)
        return lambda points, cap: gpu_scan_points(A, G, angles, tolerance, points, cap, relative, single=single)

    search._scanner = scanner


def search_benchmark() -> None:
    """One large search: CPU (every angle / refined) vs GPU; the same records?"""
    from dataclasses import replace

    from MLM import search
    from MLM.search import SearchParams, find_candidates
    from MLM.structure import MoireStructure

    pto = MoireStructure.from_poscar("moire_structures/PTO_STO/pto_tetra_monolayer.vasp", "pto")
    sto = MoireStructure.from_poscar("moire_structures/PTO_STO/STO_centered_unit_cell_cubic_monolayer.vasp", "sto")
    graphene = MoireStructure.from_poscar("moire_structures/graphene/graphene_monolayer.vasp", "graphene")
    cases = [
        ("PTO/STO rigid, 0.001° grid 0–90°, |n| <= 60", pto, sto,
         SearchParams(degmin=0.0, degmax=90.0, degstep=0.001, dtol=2e-3, goodangles=(90.0,), include_axes=True,
                      nmin=-60, nmax=60), (0.0, 0.0)),
        ("graphene bilayer, 0.001° grid, |n| <= 60", graphene, graphene,
         SearchParams(degmin=0.5, degmax=59.5, degstep=0.001, goodangles=(60.0,), include_axes=True,
                      nmin=-60, nmax=60), (0.0, 0.0)),
        ("PTO/STO strained 1 %, 0.01° grid 0–45°, |n| <= 20", pto, sto,
         SearchParams(degmin=0.0, degmax=45.0, degstep=0.01, goodangles=(90.0,), include_axes=True,
                      nmin=-20, nmax=20), (0.0, 1.0)),
    ]
    original = search._scanner
    for name, lower, upper, params, strain in cases:
        print(f"\n{name}")
        out = {}
        for label, refine, gpu in (("cpu every angle", False, False), ("cpu refined", None, False),
                                   ("gpu (fp32 + fp64)", False, True)):
            search._scanner = original
            if gpu:
                use_gpu()
                find_candidates(lower, upper, replace(params, degmax=params.degmin + 1), strain_limits=strain)  # warm
            start = time.perf_counter()
            records = find_candidates(lower, upper, replace(params, refine=refine), strain_limits=strain)
            out[label] = (time.perf_counter() - start, [r.id for r in records])
            print(f"  {label:20s} {out[label][0]:7.2f} s  {len(records)} records")
        search._scanner = original
        base = out["cpu every angle"]
        print("  same records: " + str(all(v[1] == base[1] for v in out.values())) + "; speed-up: "
              + ", ".join(f"{k} {base[0] / v[0]:.1f}x" for k, v in out.items() if k != "cpu every angle"))


def stack_benchmark() -> None:
    """5-layer graphene on the 0.001° grid (3000 atoms): CPU 1 and 18 processes vs GPU (1 process)."""
    import shutil
    import tempfile

    from MLM import search
    from MLM.index import load_index
    from MLM.search import Filters, SearchParams, SearchSchedule, build_stack
    from MLM.structure import MoireStructure

    root = MoireStructure.from_poscar("moire_structures/graphene/graphene_monolayer.vasp", "graphene")
    params = SearchParams(degmin=0.5, degmax=59.5, degstep=0.001, goodangles=(60.0,), include_axes=True,
                          n_step=10, n_limit=400)
    filters = Filters(max_residual=1e-3, max_layer_residual=1e-3)
    original = search._scanner
    tables = {}
    for label, workers, gpu in (("cpu, 18 processes", 18, False), ("cpu, 1 process", 1, False),
                                ("gpu, 1 process", 1, True)):
        search._scanner = original
        if gpu:
            use_gpu()
        run_dir = tempfile.mkdtemp(prefix="mlm_gpu_")
        start = time.perf_counter()
        result = build_stack([root] * 5, SearchSchedule(params), filters, run_dir=run_dir, max_atoms=3000,
                             workers=workers, index_format="sqlite", log=None)
        seconds = time.perf_counter() - start
        tables[label] = load_index(run_dir).drop(columns="path").reset_index(drop=True)
        print(f"  {label:20s} {seconds:7.1f} s  rounds " + " / ".join(f"{r.seconds:.1f}" for r in result.reports
                                                                      if r.seconds is not None))
        shutil.rmtree(run_dir)
    search._scanner = original
    first = next(iter(tables.values()))
    print("  same index: " + str(all(table.equals(first) for table in tables.values())))


if __name__ == "__main__":
    {"kernels": kernels, "search": search_benchmark, "stack": stack_benchmark}[
        sys.argv[1] if len(sys.argv) > 1 else "kernels"]()
