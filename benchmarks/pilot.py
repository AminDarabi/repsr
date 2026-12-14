# This file is developed by Amin Darabi as part of the project of
# the course "Geometric Modeling and shape analysis" (IFT6113) at the
# Université de Montréal (UdeM) in Fall 2024.
"""
Pilot benchmark: the three solvers on a few hard scans, many parameters.

Every solver (``fused``, and ``python``: iPSR around the NumPy Poisson
solver as a black box, ``repsr ipsr``) runs a baseline and one
variation of every parameter at a time, on scans which come with a ground
truth. Every run is logged in a JSON file (``out/result.json``) with its full
configuration, the data it used, its time, its iterations and its scores,
to choose the parameters of a longer benchmark.

Usage (from the root of the repository)::

    python benchmarks/pilot.py                 # run what is not logged yet
    python benchmarks/pilot.py --list          # only list the runs
    python benchmarks/pilot.py --only baseline # the runs matching a text
    python benchmarks/pilot.py --force         # run again what is logged

The file is written after every run, and a run that is already logged is
skipped: the benchmark can be interrupted and started again. Every run is a
separate process, stopped after ``--timeout`` seconds.
"""

import argparse
import datetime
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The scans: reconbench shapes (data/reconbench), which come with a closed
# ground truth mesh, sampled in ``eval/<shape>``.
DATASETS = {
    'daratech_1': {
        'path': 'data/reconbench/scan/daratech_1.npz',
        'surface': 'data/reconbench/eval/daratech/pointcloud.npz',
        'occupancy': 'data/reconbench/eval/daratech/points.npz',
        'why': 'thin plates and holes (the shape with the lowest scores), '
               'dense and clean scan',
    },
    'anchor_2': {
        'path': 'data/reconbench/scan/anchor_2.npz',
        'surface': 'data/reconbench/eval/anchor/pointcloud.npz',
        'occupancy': 'data/reconbench/eval/anchor/points.npz',
        'why': 'deep cavities, noisy scan (median error 0.4% of the '
               'diagonal)',
    },
}

# Baseline of every solver: the defaults of the package, random initial
# normals. The threshold is the default of the solver.
COMMON = {
    'max_iter': 30, 'depth': 10, 'k_neighbors': 10, 'init_method': 'random',
    'weighted': False, 'point_weight': 10.0,
    'scale': 1.1, 'seed': 0,
}
BASELINES = {
    'fused': {
        **COMMON, 'threshold': 0.01, 'start_depth': None, 'coarse_iters': 5,
        'boundary': 'dirichlet', 'watertight': False, 'full_depth': 5,
        'samples_per_node': 1.5, 'k_area': 16, 'cg_tol': 1e-3,
        'cg_iters': 100,
    },
    'python': {**COMMON, 'threshold': 0.175},
}

# One parameter at a time around the baseline.
COMMON_VARIATIONS = [
    ('seed', 1), ('seed', 2),
    ('init_method', 'visibility'), ('init_method', 'heuristic'),
    ('init_method', 'estimate'),
    ('k_neighbors', 5), ('k_neighbors', 20), ('k_neighbors', 40),
    ('threshold', 0.175), ('threshold', 0.05), ('threshold', 0.01),
    ('depth', 8),
    ('point_weight', 2.0), ('point_weight', 40.0),
    ('scale', 1.01), ('scale', 1.5),
    ('weighted', True),
    ('max_iter', 60),
]
VARIATIONS = {
    'fused': COMMON_VARIATIONS + [
        ('start_depth', 4), ('start_depth', 5), ('start_depth', 99),
        ('coarse_iters', 2), ('coarse_iters', 10),
        ('boundary', 'neumann'), ('watertight', True),
        ('cg_tol', 1e-2), ('cg_tol', 1e-5),
    ],
    # the slowest solver: without the longest runs
    'python': [v for v in COMMON_VARIATIONS
               if v not in (('max_iter', 60), ('threshold', 0.01))],
}
SOLVERS = ('fused', 'python')

METRICS = {
    'time_s': 'wall time of the reconstruction call (not the scoring)',
    'peak_memory_mb': 'peak memory of the process of the run, with the '
                      'libraries and the scoring',
    'iterations': 'normal updates done (all the stages for fused)',
    'stage_iterations': 'fused: updates per stage, coarse to fine '
                        '[samples of the stage, updates]',
    'converged': 'the last stopping measure is below the threshold',
    'history': 'per update: the stopping measure (mean of the 0.1% largest '
               'normal changes), the mean change, the faces of the mesh; '
               'fused also: the samples of the stage and the time since '
               'the start',
    'flipped_at_end': 'python: the result came out inside out and '
                      'was flipped',
    'chamfer': 'mean of accuracy and completeness, / scale',
    'accuracy': 'mean distance from the mesh to the true surface, / scale',
    'completeness': 'mean distance from the true surface to the mesh, '
                    '/ scale',
    'f_score_1': 'F-score with a distance threshold of 1% of the scale',
    'f_score_05': 'F-score with a distance threshold of 0.5% of the scale',
    'iou': 'volume intersection over union with the true shape, on the '
           'points of the occupancy file',
    'normal_consistency': 'mean |cos| between the normals of the mesh and '
                          'of the true surface at nearest points, both ways',
    'orientation': 'share of the input points whose final normal is on the '
                   'side of the true normal (of the nearest true surface '
                   'point)',
    'angle_mean_deg / angle_rmse_deg': 'angle between the final and the '
                                       'true normals of the input points',
    'unoriented_angle_mean_deg': 'the same angle, sign ignored',
    'mesh': 'vertices, faces, signed volume, connected pieces as returned '
            'and after merging coincident vertices, boundary edges after '
            'merging (0 for a closed mesh), share of the faces in the '
            'largest piece',
    'note': 'distances are to 100000 samples of the surfaces: about 0.1% '
            'of the scale is the floor of chamfer, accuracy and '
            'completeness',
}


def rounded(value, digits=6):
    """Floats rounded to ``digits`` significant digits, for the JSON."""
    if isinstance(value, dict):
        return {k: rounded(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(v, digits) for v in value]
    if isinstance(value, float):
        return float(f"{value:.{digits}g}") if value == value else None
    return value


# ---------------------------------------------------------------- one run

def peak_memory_mb():
    """Peak memory of this process (None if unknown)."""
    try:
        import psutil
        info = psutil.Process().memory_info()
        return getattr(info, 'peak_wset', info.rss) / 2 ** 20
    except ImportError:
        try:
            import resource
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        except ImportError:
            return None


def load_points(path):
    """Positions of a scan (.npz with ``points``, .xyz, or a point cloud)."""
    import numpy as np
    if path.endswith('.npz'):
        with np.load(path, allow_pickle=False) as data:
            return np.asarray(data['points'], dtype=np.float64)
    if path.endswith('.xyz'):
        return np.loadtxt(path)[:, :3]
    import open3d as o3d
    return np.asarray(o3d.io.read_point_cloud(path).points)


def top_change(new, old):
    """iPSR stopping measure and the mean change of the normals."""
    import numpy as np
    change = np.linalg.norm(new - old, axis=1)
    top = np.sort(change)[-int(np.ceil(len(change) / 1000)):]
    return float(top.mean()), float(change.mean())


def reconstruct(points, solver, config):
    """Run a solver; returns the meshes, the normals and the history."""
    import numpy as np
    import open3d as o3d
    import repsr
    from repsr import fused

    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    history = []
    start = time.perf_counter()

    if solver == 'fused':
        original = fused._update_normals

        def traced(normals, vertices, triangles, tree, k, weighted):
            new = original(normals, vertices, triangles, tree, k, weighted)
            measure, mean = top_change(new, normals)
            history.append({
                'samples': len(normals), 'faces': len(triangles),
                'measure': measure, 'mean_change': mean,
                'elapsed_s': time.perf_counter() - start})
            return new

        fused._update_normals = traced
        try:
            meshes, normals = repsr.fused_iterative_reconstruction(
                cloud, **config)
        finally:
            fused._update_normals = original
        elapsed = time.perf_counter() - start
        return meshes, normals, history, elapsed, None

    meshes, normals = repsr.iterative_poisson_reconstruction(
        cloud, **config)
    elapsed = time.perf_counter() - start
    flipped = False
    for i in range(len(normals) - 1):
        new = normals[i + 1]
        if i == len(normals) - 2 and \
                np.einsum('ij,ij->i', new, normals[i]).mean() < 0:
            new, flipped = -new, True   # the final flip is not an update
        measure, mean = top_change(new, normals[i])
        history.append({'faces': len(meshes[i].triangles),
                        'measure': measure, 'mean_change': mean})
    return meshes, normals, history, elapsed, flipped


def mesh_statistics(mesh):
    """Size, volume and connectivity of a mesh."""
    import numpy as np
    import open3d as o3d
    from repsr.utility import signed_volume

    triangles = np.asarray(mesh.triangles)
    out = {'vertices': len(mesh.vertices), 'faces': len(triangles),
           'signed_volume': signed_volume(mesh.vertices, triangles)}
    if len(triangles) == 0:
        return out
    out['pieces'] = len(mesh.cluster_connected_triangles()[1])
    welded = o3d.geometry.TriangleMesh(mesh)
    extent = np.linalg.norm(mesh.get_max_bound() - mesh.get_min_bound())
    welded.merge_close_vertices(1e-9 * extent + 1e-12)
    welded.remove_degenerate_triangles()
    sizes = np.asarray(welded.cluster_connected_triangles()[1])
    t = np.asarray(welded.triangles)
    edges = np.sort(np.concatenate(
        [t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    counts = np.unique(edges, axis=0, return_counts=True)[1]
    out.update({
        'pieces_merged': len(sizes),
        'largest_piece_share': float(sizes.max() / sizes.sum()),
        'boundary_edges_merged': int((counts == 1).sum()),
        'non_manifold_edges_merged': int((counts > 2).sum())})
    return out


def score(mesh, normals, points, dataset):
    """Scores of the final mesh and normals against the ground truth."""
    import numpy as np
    import open3d as o3d
    from scipy.spatial import cKDTree

    with np.load(os.path.join(ROOT, dataset['surface']),
                 allow_pickle=False) as data:
        true_points = data['points'].astype(np.float64)
        true_normals = data['normals'].astype(np.float64)
        scale = float(data['scale'])
    true_tree = cKDTree(true_points)

    # the normals of the input points
    dot = np.einsum('ij,ij->i', normals,
                    true_normals[true_tree.query(points)[1]]).clip(-1, 1)
    angle = np.degrees(np.arccos(dot))
    out = {
        'orientation': float((dot > 0).mean()),
        'angle_mean_deg': float(angle.mean()),
        'angle_rmse_deg': float(np.sqrt((angle ** 2).mean())),
        'unoriented_angle_mean_deg': float(
            np.degrees(np.arccos(np.abs(dot))).mean()),
        'scale': scale,
    }
    if len(mesh.triangles) == 0:
        return out

    # the surface
    o3d.utility.random.seed(0)
    mesh.compute_triangle_normals()
    sample = mesh.sample_points_uniformly(
        len(true_points), use_triangle_normal=True)
    mine, mine_normals = np.asarray(sample.points), np.asarray(sample.normals)
    to_truth, nearest_truth = true_tree.query(mine)
    to_mesh, nearest_mesh = cKDTree(mine).query(true_points)
    out['accuracy'] = float(to_truth.mean() / scale)
    out['completeness'] = float(to_mesh.mean() / scale)
    out['chamfer'] = (out['accuracy'] + out['completeness']) / 2
    for name, tau in (('f_score_1', 0.01), ('f_score_05', 0.005)):
        precision = (to_truth < tau * scale).mean()
        recall = (to_mesh < tau * scale).mean()
        out[name] = float(2 * precision * recall /
                          max(precision + recall, 1e-12))
    out['normal_consistency'] = float((
        np.abs(np.einsum('ij,ij->i', mine_normals,
                         true_normals[nearest_truth])).mean() +
        np.abs(np.einsum('ij,ij->i', true_normals,
                         mine_normals[nearest_mesh])).mean()) / 2)

    # the volume
    with np.load(os.path.join(ROOT, dataset['occupancy']),
                 allow_pickle=False) as data:
        query = data['points'].astype(np.float32)
        truth = np.unpackbits(data['occupancies'])[:len(query)].astype(bool)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    inside = scene.compute_occupancy(o3d.core.Tensor(query)).numpy() > 0.5
    out['iou'] = float((inside & truth).sum() /
                       max((inside | truth).sum(), 1))
    return out


def worker(spec_path, result_path):
    """Run one configuration and write its record."""
    with open(spec_path, encoding='utf-8') as file:
        spec = json.load(file)
    dataset = DATASETS[spec['dataset']]
    record = {}
    try:
        points = load_points(os.path.join(ROOT, dataset['path']))
        meshes, normals, history, elapsed, flipped = reconstruct(
            points, spec['solver'], spec['config'])
        stages = []
        for item in history:
            samples = item.get('samples', len(points))
            if stages and stages[-1][0] == samples:
                stages[-1][1] += 1
            else:
                stages.append([samples, 1])
        threshold = spec['config']['threshold']
        record.update({
            'status': 'ok',
            'time_s': elapsed,
            'iterations': len(history),
            'time_per_iteration_s': elapsed / max(len(history), 1),
            'stage_iterations': stages,
            'converged': bool(history and
                              history[-1]['measure'] < threshold),
            'last_measure': history[-1]['measure'] if history else None,
            'meshes_returned': len(meshes),
            'history': history,
        })
        if flipped is not None:
            record['flipped_at_end'] = flipped
        record['mesh'] = mesh_statistics(meshes[-1])
        record['result'] = score(meshes[-1], normals[-1], points, dataset)
    except Exception as error:   # noqa: BLE001 (logged in the record)
        record.update({'status': 'error',
                       'error': f"{type(error).__name__}: {error}",
                       'traceback': traceback.format_exc()})
    record['peak_memory_mb'] = peak_memory_mb()
    with open(result_path, 'w', encoding='utf-8') as file:
        json.dump(rounded(record), file)


# ------------------------------------------------------------- the driver

def fingerprint(path):
    """Size and SHA-1 of a file."""
    digest = hashlib.sha1()
    with open(path, 'rb') as file:
        for block in iter(lambda: file.read(1 << 20), b''):
            digest.update(block)
    return {'bytes': os.path.getsize(path), 'sha1': digest.hexdigest()}


def environment():
    """The machine and the versions of the libraries."""
    import numpy
    import scipy
    import open3d
    import repsr

    def git(*args):
        try:
            return subprocess.run(
                ['git', *args], cwd=ROOT, capture_output=True, text=True,
                check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    status = git('status', '--porcelain')
    return {
        'platform': platform.platform(),
        'processor': platform.processor(),
        'cpu_count': os.cpu_count(),
        'python': platform.python_version(),
        'numpy': numpy.__version__, 'scipy': scipy.__version__,
        'open3d': open3d.__version__, 'repsr': repsr.__version__,
        'git_commit': git('rev-parse', 'HEAD'),
        'git_uncommitted_changes': bool(status) if status is not None
        else None,
    }


def planned_runs(datasets, solvers):
    """The runs, solver by solver (the fastest first)."""
    runs = []
    for solver in solvers:
        for name in datasets:
            labels = [('baseline', {})] + [
                (f"{key}={value}", {key: value})
                for key, value in VARIATIONS[solver]
                if BASELINES[solver][key] != value]
            for label, change in labels:
                runs.append({
                    'id': f"{name}/{solver}/{label}",
                    'dataset': name, 'solver': solver, 'varied': label,
                    'config': {**BASELINES[solver], **change}})
    return runs


def describe_datasets(names):
    """Path, size and fingerprint of the scans."""
    out = {}
    for name in names:
        dataset = DATASETS[name]
        path = os.path.normpath(os.path.join(ROOT, dataset['path']))
        out[name] = {
            **dataset, 'absolute_path': path,
            'points': int(len(load_points(path))), **fingerprint(path)}
    return out


def save(path, log):
    """Write the log (through a temporary file: never half written)."""
    log['updated'] = datetime.datetime.now().isoformat(timespec='seconds')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = path + '.tmp'
    with open(temporary, 'w', encoding='utf-8') as file:
        json.dump(log, file, indent=1)
    os.replace(temporary, path)


def main():
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--out', default=os.path.join(
        ROOT, 'out', 'result.json'), help="JSON log (default: out/result.json)")
    parser.add_argument('--datasets', nargs='+', default=list(DATASETS),
                        choices=list(DATASETS))
    parser.add_argument('--solvers', nargs='+', default=list(SOLVERS),
                        choices=list(SOLVERS))
    parser.add_argument('--only', default=None,
                        help="only the runs whose id contains this text")
    parser.add_argument('--timeout', type=float, default=1800.0,
                        help="seconds allowed to a run (default: 1800)")
    parser.add_argument('--force', action='store_true',
                        help="run again the runs already logged")
    parser.add_argument('--list', action='store_true',
                        help="list the runs and exit")
    parser.add_argument('--worker', nargs=2, metavar=('SPEC', 'RESULT'),
                        help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        worker(*args.worker)
        return

    runs = [run for run in planned_runs(args.datasets, args.solvers)
            if args.only is None or args.only in run['id']]
    if args.list:
        for run in runs:
            print(run['id'])
        print(f"{len(runs)} runs")
        return

    if os.path.exists(args.out):
        with open(args.out, encoding='utf-8') as file:
            log = json.load(file)
    else:
        log = {'schema': 1, 'created': datetime.datetime.now().isoformat(
            timespec='seconds'), 'runs': []}
    log['description'] = (
        "Pilot benchmark of repsr: every solver runs a baseline and one "
        "variation of every parameter at a time ('varied'). 'config' is "
        "the complete configuration of the run.")
    log['command'] = 'python benchmarks/pilot.py'
    log['environment'] = environment()
    log['metrics'] = METRICS
    log['baselines'] = BASELINES
    log.setdefault('datasets', {}).update(describe_datasets(args.datasets))
    done = {run['id']: i for i, run in enumerate(log['runs'])}

    for number, run in enumerate(runs, 1):
        previous = done.get(run['id'])
        if previous is not None and not args.force and \
                log['runs'][previous].get('status') == 'ok' and \
                log['runs'][previous].get('config') == run['config']:
            print(f"[{number}/{len(runs)}] {run['id']}: already logged",
                  flush=True)
            continue
        record = {
            **run, 'data_path': DATASETS[run['dataset']]['path'],
            'seed': run['config']['seed'],
            'function': 'repsr.fused_iterative_reconstruction'
            if run['solver'] == 'fused'
            else 'repsr.iterative_poisson_reconstruction',
            'started': datetime.datetime.now().isoformat(timespec='seconds'),
            'timeout_s': args.timeout}
        with tempfile.TemporaryDirectory() as folder:
            spec = os.path.join(folder, 'spec.json')
            result = os.path.join(folder, 'result.json')
            with open(spec, 'w', encoding='utf-8') as file:
                json.dump(run, file)
            begin = time.perf_counter()
            try:
                process = subprocess.run(
                    [sys.executable, os.path.abspath(__file__), '--worker',
                     spec, result], cwd=ROOT, timeout=args.timeout,
                    capture_output=True, text=True, errors='replace')
                if os.path.exists(result):
                    with open(result, encoding='utf-8') as file:
                        record.update(json.load(file))
                else:
                    record.update({
                        'status': 'crashed',
                        'error': f"exit code {process.returncode}",
                        'stderr_tail': process.stderr[-2000:]})
            except subprocess.TimeoutExpired:
                record.update({'status': 'timeout',
                               'error': f"stopped after {args.timeout} s"})
            record['process_time_s'] = round(time.perf_counter() - begin, 2)
        if previous is None:
            done[run['id']] = len(log['runs'])
            log['runs'].append(record)
        else:
            log['runs'][previous] = record
        save(args.out, log)
        result = record.get('result', {})
        print(f"[{number}/{len(runs)}] {run['id']}: {record['status']} "
              f"{record.get('time_s', 0):.1f}s, "
              f"{record.get('iterations', '-')} iterations, converged "
              f"{record.get('converged', '-')}, orientation "
              f"{100 * result.get('orientation', float('nan')):.1f}%, "
              f"chamfer {100 * result.get('chamfer', float('nan')):.3f}%, "
              f"IoU {100 * result.get('iou', float('nan')):.1f}%"
              + (f" | {record['error']}" if 'error' in record else ''),
              flush=True)
    print(f"log: {args.out}")


if __name__ == '__main__':
    main()
