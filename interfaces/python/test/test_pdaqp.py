"""Tests that check the solution with the KKT conditions, and that trees and generated code agree with the solution."""
import ctypes
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from pdaqp import MPQP, _lib

rng_seeds = range(6)


def random_mpqp(seed, n=3, nth=2, m=8):
    rng = np.random.default_rng(seed)
    M, B = rng.standard_normal((n, n)), 0.2 * rng.standard_normal((m, nth))
    return dict(H=M @ M.T + 0.1 * np.eye(n), f=rng.standard_normal(n), F=rng.standard_normal((n, nth)),
                A=rng.standard_normal((m, n)), b=rng.random(m) + 0.1 + 2 * np.abs(B).sum(axis=1), B=B,
                thmin=-np.ones(nth) * 1.5, thmax=np.ones(nth) * 2)


def find_region(mpqp, th, tol=1e-9):
    return next((cr for cr in mpqp.CRs if np.all(cr.Ath @ th <= cr.bth + tol)), None)


def check_kkt(q, mpqp, eq=(), n_points=300, seed=0):
    """ Returns the number of parameters that are in a region """
    rng, found = np.random.default_rng(seed), 0
    for _ in range(n_points):
        th = rng.uniform(q['thmin'], q['thmax'])
        cr = find_region(mpqp, th)
        if cr is None:
            continue
        found += 1
        th1 = np.append(th, 1)
        x, lam, AS = cr.z @ th1, cr.lam @ th1, cr.AS
        slack = q['b'] + q['B'] @ th - q['A'] @ x
        assert np.min(slack) > -1e-6
        assert np.allclose(slack[AS], 0, atol=1e-6)
        assert np.all(lam[~np.isin(AS, eq)] > -1e-6)
        assert np.allclose(q['H'] @ x + q['f'] + q['F'] @ th + q['A'][AS].T @ lam, 0, atol=1e-6)
    return found


@pytest.mark.parametrize("seed", rng_seeds)
def test_kkt(seed):
    q = random_mpqp(seed)
    p = MPQP(**q)
    p.solve(settings={'store_dual': True})
    assert p.solution_info.status == 'Solved' and len(p.CRs) == p.solution_info.nCR > 1
    assert check_kkt(q, p) == 300 # (x = 0 is feasible for all parameters)


def test_equality_and_outputs():
    q = random_mpqp(1)
    p = MPQP(**q, eq_inds=[2])
    p.solve({'store_dual': True})
    assert all(2 in cr.AS for cr in p.CRs)
    assert check_kkt(q, p, eq=[2]) > 200
    p2 = MPQP(**q, eq_inds=[2], out_inds=[2, 0])
    p2.solve()
    th = np.array([0.2, -0.3])
    assert np.allclose(find_region(p2, th).z @ np.append(th, 1), (find_region(p, th).z @ np.append(th, 1))[[2, 0]])


def test_lower_bounds():
    q = random_mpqp(3, m=4)
    bl = -0.7 * np.ones(4)
    p, p2 = MPQP(**q, bl=bl), MPQP(**dict(q, A=np.vstack((q['A'], -q['A'])), b=np.append(q['b'], -bl),
                                          B=np.vstack((q['B'], -q['B']))))
    p.solve(); p2.solve()
    assert p.constraint_ids is not None
    for th in np.random.default_rng(0).uniform(-1.5, 2, (100, 2)):
        a, b = find_region(p, th), find_region(p2, th)
        assert (a is None) == (b is None)
        if a is not None:
            assert np.allclose(a.z @ np.append(th, 1), b.z @ np.append(th, 1), atol=1e-6)


@pytest.mark.parametrize("options", [{}, {'clipping': True}, {'dual': True}])
def test_tree(options):
    q = random_mpqp(4)
    p = MPQP(**q)
    p.solve({'store_dual': True})
    bst = p.build_tree(**options)
    c = bst.certify()
    assert c.certified and c.max_error < 1e-6
    for th in np.random.default_rng(1).uniform(-1.5, 2, (200, 2)):
        cr = find_region(p, th)
        assert np.allclose(bst.evaluate(th), cr.z @ np.append(th, 1), atol=1e-6)
        # Traverse the nodes
        i = 0
        while bst.nodes[i].left_id is not None:
            node = bst.nodes[i]
            i = node.left_id if node.affine_mapping @ np.append(th, -1) <= 0 else node.right_id
        z = bst.nodes[i].affine_mapping @ np.append(th, 1)
        if bst.clipping is not None:
            z = np.clip(z, *bst.clipping)
        assert np.allclose(z, bst.evaluate(th), atol=1e-9)
        if options.get('dual'):
            lam = np.zeros(len(q['b']))
            lam[cr.AS] = cr.lam @ np.append(th, 1)
            assert np.allclose(bst.evaluate_dual(th), lam, atol=1e-6)


@pytest.mark.parametrize("name, out_inds", [("dcmotor", [0]), ("aircraft", [0, 1])])
@pytest.mark.parametrize("clipping", [False, True])
def test_ill_conditioned(name, out_inds, clipping):
    # MPC problems from LinearMPC.jl with regions that are so thin that some LPs fail when building and certifying the tree
    data = json.loads((Path(__file__).parent / 'data' / f'{name}.json').read_text())
    p = MPQP(**{k: np.array(v) for k, v in data.items()}, out_inds=out_inds)
    p.solve()
    assert p.solution_info.status == 'Solved'
    assert p.build_tree(clipping=clipping).certify().max_error < 1e-4


def mpc_problem(N=5):
    # Double integrator with limits on the control signal and the states
    A, B = np.array([[1, 1], [0, 1]]), np.array([[0.5], [1]])
    Phi = np.vstack([np.linalg.matrix_power(A, k + 1) for k in range(N)])
    G = np.block([[np.linalg.matrix_power(A, k - j) @ B if j <= k else np.zeros((2, 1)) for j in range(N)] for k in range(N)])
    return dict(H=G.T @ G + 0.1 * np.eye(N), f=np.zeros(N), F=G.T @ Phi, A=np.vstack((np.eye(N), -np.eye(N), G, -G)),
                b=np.append(np.ones(2 * N), np.full(4 * N, 3.0)), B=np.vstack((np.zeros((2 * N, 2)), -Phi, Phi)),
                thmin=-3 * np.ones(2), thmax=3 * np.ones(2))


def compile_law(path, float_type):
    subprocess.run(['cc', '-std=c99', '-Wall', '-Wextra', '-Wno-unused-variable', '-Werror', '-shared', '-fPIC', '-o', str(path / 'law.so'),
                    str(path / 'law.c'), '-lm'], check=True)
    law, (ctype, dtype) = ctypes.CDLL(str(path / 'law.so')).law_evaluate, {
        'float': (ctypes.c_float, np.float32), 'double': (ctypes.c_double, np.float64)}[float_type]

    def evaluate(th, n_out):
        th, x = np.array(th, dtype=dtype), np.zeros(n_out, dtype=dtype)
        law(th.ctypes.data_as(ctypes.POINTER(ctype)), x.ctypes.data_as(ctypes.POINTER(ctype)))
        return x
    return evaluate


@pytest.mark.parametrize("options", [{}, {'clipping': True}, {'symmetry': True}, {'lattice': 4}, {'max_rows': 12}])
@pytest.mark.parametrize("name", ["mpc", "random"])
def test_lattice(name, options):
    q, options = mpc_problem() if name == "mpc" else random_mpqp(4), {'lattice': True, **options}
    if options.get('symmetry') and name == "random":
        q['f'] = np.zeros(3)
        q['A'], q['b'], q['B'] = np.vstack((q['A'], -q['A'])), np.tile(q['b'], 2), np.vstack((q['B'], -q['B']))
        q['thmax'] = -q['thmin']
    p = MPQP(**q, out_inds=[0, 1])
    p.solve()
    bst, ordinary = p.build_tree(**options), p.build_tree(**{k: v for k, v in options.items() if k not in ('lattice', 'max_rows')})
    assert bst.certify(tol=1e-4).certified
    assert (bst.mirror_id is not None) == options.get('symmetry', False)
    assert len(bst.nodes) < len(ordinary.nodes)
    n_tested = 0
    for th in np.random.default_rng(1).uniform(q['thmin'], q['thmax'], (300, 2)):
        cr = find_region(p, th)
        if cr is None:
            continue
        n_tested += 1
        assert np.allclose(bst.evaluate(th), cr.z @ np.append(th, 1), atol=1e-4)
        if bst.mirror_id is not None:
            continue
        i, n_rows = 0, 0
        while bst.nodes[i].left_id is not None: # Traverse the nodes
            node = bst.nodes[i]
            i, n_rows = node.left_id if node.affine_mapping @ np.append(th, -1) <= 0 else node.right_id, n_rows + 1
        leaf = bst.nodes[i].lattice
        z = np.array([out.evaluate(th) for out in leaf])
        if bst.clipping is not None:
            z = np.clip(z, *bst.clipping)
        assert np.allclose(z, bst.evaluate(th), atol=1e-9)
        laws = [{tuple(law) for term in out.terms for law in term} for out in leaf]
        assert max(len(x) for x in laws) <= (16 if options['lattice'] is True else options['lattice'])
        assert n_rows + sum(len(x) for x in laws) <= bst.worst_case_rows
    assert n_tested > 50


def test_lattice_does_not_depend_on_number_of_threads(tmp_path):
    p = MPQP(**mpc_problem(6), out_inds=[0])
    p.solve()
    code = []
    for num_threads in (1, 2, 8):
        p.build_tree(lattice=True, num_threads=num_threads).codegen(dir=str(tmp_path), fname='law')
        code.append((tmp_path / 'law.c').read_text())
    assert code[0] == code[1] == code[2]


@pytest.mark.skipif(shutil.which("cc") is None, reason="no C compiler")
@pytest.mark.parametrize("float_type, compress", [('float', None), ('float', True), ('double', False), ('double', True)])
@pytest.mark.parametrize("options", [{}, {'clipping': True}, {'symmetry': True}])
def test_lattice_codegen(tmp_path, float_type, compress, options):
    p = MPQP(**mpc_problem(6), out_inds=[0, 2])
    p.solve()
    bst = p.build_tree(lattice=True, **options)
    bst.codegen(dir=str(tmp_path), fname='law', float_type=float_type, compress=compress)
    evaluate, n_tested = compile_law(tmp_path, float_type), 0
    for th in np.random.default_rng(2).uniform(-3, 3, (500, 2)):
        cr = find_region(p, th, tol=-1e-5) # (float32)
        if cr is not None:
            n_tested += 1
            assert np.allclose(evaluate(th, 2), bst.evaluate(th), atol=1e-4)
    assert n_tested > 100


@pytest.mark.skipif(shutil.which("cc") is None, reason="no C compiler")
@pytest.mark.parametrize("float_type", ['float', 'double'])
@pytest.mark.parametrize("options", [{}, {'lattice': True}, {'symmetry': True}, {'lattice': True, 'symmetry': True}])
def test_reduce_parameters(tmp_path, float_type, options):
    # The solution only depends on two linear combinations of six parameters, where one is fixed
    q, L = mpc_problem(), np.random.default_rng(4).uniform(-1, 1, (2, 6))
    q.update(F=q['F'] @ L, B=q['B'] @ L, thmin=-np.ones(6), thmax=np.ones(6))
    q['thmin'][3] = q['thmax'][3] = 0 if options.get('symmetry') else 0.2
    p = MPQP(**q)
    p.solve()
    bst, sizes = p.build_tree(**options), []
    assert (bst.mirror_id is not None) == options.get('symmetry', False)
    for reduce_parameters in (False, True, None):
        path = tmp_path / str(reduce_parameters)
        bst.codegen(dir=str(path), fname='law', float_type=float_type, reduce_parameters=reduce_parameters)
        code, header = (path / 'law.c').read_text(), (path / 'law.h').read_text()
        assert ('N_REDUCED 2' in code + header) == (reduce_parameters is not False)
        sizes.append(len(code))
        evaluate, n_tested = compile_law(path, float_type), 0
        for th in np.random.default_rng(5).uniform(-1, 1, (300, 6)):
            if find_region(p, th[p.free_ids], tol=-1e-5) is not None:
                n_tested += 1
                assert np.allclose(evaluate(th, 5), bst.evaluate(th), atol=1e-4 if float_type == 'float' else 1e-8)
        assert n_tested > 100
    assert sizes[1] < sizes[0]


@pytest.mark.skipif(shutil.which("cc") is None, reason="no C compiler")
def test_reduce_parameters_dual(tmp_path):
    q, L = mpc_problem(), np.random.default_rng(4).uniform(-1, 1, (2, 6))
    q.update(F=q['F'] @ L, B=q['B'] @ L, thmin=-np.ones(6), thmax=np.ones(6))
    p = MPQP(**q)
    p.solve({'store_dual': True})
    bst = p.build_tree(dual=True)
    bst.codegen(dir=str(tmp_path), fname='law', float_type='double', reduce_parameters=True)
    subprocess.run(['cc', '-Wall', '-Werror', '-shared', '-fPIC', '-o', str(tmp_path / 'law.so'), str(tmp_path / 'law.c'), '-lm'], check=True)
    law, P, n_tested = ctypes.CDLL(str(tmp_path / 'law.so')).law_evaluate, ctypes.POINTER(ctypes.c_double), 0
    for th in np.random.default_rng(5).uniform(-1, 1, (300, 6)):
        if find_region(p, th, tol=-1e-6) is not None:
            z, lam = np.zeros(5), np.zeros(len(q['b']))
            law(th.ctypes.data_as(P), z.ctypes.data_as(P), lam.ctypes.data_as(P))
            assert np.allclose(z, bst.evaluate(th), atol=1e-8) and np.allclose(lam, bst.evaluate_dual(th), atol=1e-7)
            n_tested += 1
    assert n_tested > 100


def test_parameters_are_not_reduced_if_all_are_needed(tmp_path):
    p = MPQP(**random_mpqp(5))
    p.solve()
    for lattice in (False, True):
        p.codegen(dir=str(tmp_path), fname='law', lattice=lattice, reduce_parameters=True)
        assert 'REDUCED' not in (tmp_path / 'law.c').read_text() + (tmp_path / 'law.h').read_text()


def test_invalid_lattice_options(tmp_path):
    p = MPQP(**random_mpqp(5))
    p.solve({'store_dual': True})
    for options in ({'lattice': 17}, {'lattice': -1}, {'lattice': True, 'dual': True}, {'lattice': True, 'max_error': 0.1}):
        with pytest.raises(ValueError):
            p.build_tree(**options)
    for options in ({'store_offset': True}, {'store_transpose': True}):
        with pytest.raises(ValueError):
            p.codegen(dir=str(tmp_path), fname='law', lattice=True, **options)


@pytest.mark.skipif(shutil.which("cc") is None, reason="no C compiler")
@pytest.mark.parametrize("options", [{}, {'clipping': True}, {'store_offset': True, 'store_transpose': True}])
def test_codegen(tmp_path, options):
    p = MPQP(**random_mpqp(5))
    p.solve()
    assert p.codegen(dir=str(tmp_path / 'code'), fname='law', float_type='double', **options) == 1
    subprocess.run(['cc', '-shared', '-fPIC', '-o', str(tmp_path / 'law.so'), str(tmp_path / 'code' / 'law.c'), '-lm'],
                   check=True)
    f, bst = ctypes.CDLL(str(tmp_path / 'law.so')).law_evaluate, p.build_tree(clipping=options.get('clipping', False))
    P = ctypes.POINTER(ctypes.c_double)
    for th in np.random.default_rng(2).uniform(-1.5, 2, (200, 2)):
        x = np.zeros(3)
        f(th.ctypes.data_as(P), x.ctypes.data_as(P))
        assert np.allclose(x, bst.evaluate(th), atol=1e-9)
    assert p.codegen(dir=str(tmp_path / 'small'), max_reals=1) == -1


@pytest.mark.skipif(shutil.which("cc") is None, reason="no C compiler")
@pytest.mark.parametrize("options", [{'compress': False}, {'compress': True}, {'symmetry': True}])
def test_derivative_from_offset(tmp_path, options):
    q = dict(simple_problem(), bl=-np.ones(2)) # (symmetric)
    q['B'] = np.zeros((2, 2))
    p = MPQP(**q)
    p.solve()
    p.codegen(dir=str(tmp_path), fname='law', float_type='double', store_offset=True, **options)
    assert ('is_mirrored' in (tmp_path / 'law.c').read_text()) == options.get('symmetry', False)
    subprocess.run(['cc', '-shared', '-fPIC', '-o', str(tmp_path / 'law.so'), str(tmp_path / 'law.c'), '-lm'], check=True)
    lib, P = ctypes.CDLL(str(tmp_path / 'law.so')), ctypes.POINTER(ctypes.c_double)
    offset = ctypes.c_int.in_dll(lib, 'law_feedback_offset')
    feedbacks = ctypes.cast(ctypes.addressof(ctypes.c_double.in_dll(lib, 'law_feedbacks')), P)

    def evaluate(th):
        x = np.zeros(2)
        lib.law_evaluate(th.ctypes.data_as(P), x.ctypes.data_as(P))
        return x

    n_tested, step = 0, 1e-5
    for th in np.random.default_rng(3).uniform(-3, 3, (200, 2)):
        if find_region(p, th, tol=-1e-3) is None:
            continue # (close to a boundary)
        evaluate(th)
        derivative = np.array([[feedbacks[offset.value + 3 * i + j] for j in range(2)] for i in range(2)])
        numerical = np.array([(evaluate(th + step * e) - evaluate(th - step * e)) / (2 * step) for e in np.eye(2)]).T
        assert np.allclose(derivative, numerical, atol=1e-6)
        n_tested += 1
    assert n_tested > 150


@pytest.mark.skipif(shutil.which("cc") is None, reason="no C compiler")
def test_generated_code_can_be_used_with_the_library(tmp_path):
    p = MPQP(**simple_problem())
    p.solve({'store_dual': True})
    p.codegen(dir=str(tmp_path), dual=True)
    header = Path(__file__).resolve().parents[3] / 'include' / 'pdaqp.h'
    (tmp_path / 'both.c').write_text(f'''#include "{header.as_posix()}"
#include "{(tmp_path / 'pdaqp.h').as_posix()}"
void *f[] = {{(void*)pdaqp_evaluate, (void*)pdaqp_evaluate_tree, (void*)pdaqp_feedbacks}};''')
    subprocess.run(['cc', '-fsyntax-only', str(tmp_path / 'both.c')], check=True)
    assert not hasattr(_lib.lib, 'pdaqp_evaluate') and hasattr(_lib.lib, 'pdaqp_evaluate_tree')


@pytest.mark.skipif(shutil.which("cc") is None, reason="no C compiler")
@pytest.mark.parametrize("options", [{}, {'compress': True}, {'symmetry': True, 'clipping': True}, {'dual': True}])
@pytest.mark.parametrize("free", [[0, 1, 2], [0, 2], [2, 3], [0, 3], [1]])
def test_fixed_parameters(tmp_path, options, free):
    # Compare with a problem where the fixed parameters have been eliminated by hand (the box is symmetric)
    rng, nth, m = np.random.default_rng(1), 4, 4
    H, F, B = np.array([[2, 0.5], [0.5, 1]]), rng.standard_normal((2, nth)), 0.2 * rng.standard_normal((m, nth))
    A, b, f = np.vstack((np.eye(2), rng.standard_normal((2, 2)))), np.ones(m), rng.standard_normal(2)
    fixed = [i for i in range(nth) if i not in free]
    lb, ub = -2 * np.ones(nth), 2 * np.ones(nth)
    lb[fixed] = ub[fixed] = [0.3, -0.4, 0.1][:len(fixed)]
    if options.get('symmetry'):
        B[:, fixed], f = 0, -F[:, fixed] @ lb[fixed]
    Ath, bth = np.ones((1, nth)), np.array([3 + lb[fixed].sum()])
    extra = {} if options.get('symmetry') else dict(Ath=Ath, bth=bth)
    p = MPQP(H, f, F, A, b, B, lb, ub, bl=-b, **extra)
    if extra:
        extra = dict(Ath=Ath[:, free], bth=bth - Ath[:, fixed] @ lb[fixed])
    q = MPQP(H, f + F[:, fixed] @ lb[fixed], F[:, free], A, b + B[:, fixed] @ lb[fixed], B[:, free], lb[free], ub[free],
             bl=-b + B[:, fixed] @ lb[fixed], **extra)
    p.solve({'store_dual': True})
    q.solve({'store_dual': True})
    assert list(p.free_ids) == free and list(q.free_ids) == list(range(len(free)))
    assert len(p.CRs) == len(q.CRs) >= 3 and p.CRs[0].Ath.shape[1] == len(free)
    build = {k: v for k, v in options.items() if k != 'compress'}
    tp, tq = p.build_tree(**build), q.build_tree(**build)
    assert (tp.mirror_id is not None) == options.get('symmetry', False)

    p.codegen(dir=str(tmp_path), fname='law', float_type='double', **options)
    subprocess.run(['cc', '-Wall', '-Werror', '-shared', '-fPIC', '-o', str(tmp_path / 'law.so'), str(tmp_path / 'law.c'), '-lm'],
                   check=True)
    subprocess.run(['cc', '-Wall', '-Werror', '-o', str(tmp_path / 'example'), str(tmp_path / 'law.c'),
                    str(tmp_path / 'example.c'), '-lm'], check=True)
    law, P = ctypes.CDLL(str(tmp_path / 'law.so')).law_evaluate, ctypes.POINTER(ctypes.c_double)
    n_tested = 0
    for th in rng.uniform(lb, ub, (200, nth)):
        if find_region(p, th[free], tol=-1e-6) is None:
            continue
        x = tq.evaluate(th[free])
        th[fixed] = 1e3  # (the values of the fixed parameters are ignored)
        z, lam = np.zeros(2), np.zeros(2 * m)
        law(th.ctypes.data_as(P), z.ctypes.data_as(P), lam.ctypes.data_as(P))
        assert np.allclose(tp.evaluate(th), x) and np.allclose(z, x)
        if options.get('dual'):
            assert np.allclose(tp.evaluate_dual(th), tq.evaluate_dual(th[free])) and np.allclose(lam, tq.evaluate_dual(th[free]))
        n_tested += 1
    assert n_tested > 50
    c = p.build_tree(max_error=0.05).certify()
    if c.theta is not None:
        assert len(c.theta) == nth and np.allclose(c.theta[fixed], lb[fixed])
        assert np.all(c.theta >= lb - 1e-6) and np.all(c.theta <= ub + 1e-6)
    with pytest.raises(ValueError):
        tp.evaluate(np.zeros(nth + 1))


def test_plot_with_fixed_parameters():
    pytest.importorskip("plotly")
    rng = np.random.default_rng(0)
    F, lb, ub = rng.standard_normal((2, 4)), np.array([-3, 0.5, -3, -3]), np.array([3, 0.5, 3, 3])
    p = MPQP(np.eye(2), np.zeros(2), F, np.eye(2), np.ones(2), np.zeros((2, 4)), lb, ub, bl=-np.ones(2))
    p.solve()
    axes = p.plot_solution(show=False).layout.scene
    assert axes.xaxis.title.text == 'Parameter 0' and axes.yaxis.title.text == 'Parameter 2'
    fig = p.plot_solution(fix_ids=[2], fix_vals=[0.4], show=False)
    assert fig.layout.scene.xaxis.title.text == 'Parameter 0' and fig.layout.scene.yaxis.title.text == 'Parameter 3'
    for trace in fig.data:
        for x, y, z in zip(trace.x, trace.y, trace.z):
            assert np.isclose(z, np.clip(-F[0] @ [x, 0.5, 0.4, y], -1, 1))


def test_settings_and_errors():
    q = random_mpqp(0)
    p = MPQP(**q)
    with pytest.raises(RuntimeError):
        p.build_tree()
    with pytest.raises(ValueError):
        p.solve({'not_a_setting': 1})
    p.solve({'region_limit': 2})
    assert p.solution_info.status == 'RegionLimitReached'
    p.solve({'daqp_settings': {'primal_tol': 1e-7}, 'num_threads': 2})
    assert p.solution_info.status == 'Solved'
    with pytest.raises(ValueError):
        p.build_tree(dual=True)
    with pytest.raises(ValueError):
        MPQP(**dict(q, B=np.zeros((3, 2)))).solve()
    with pytest.raises(ValueError):
        MPQP(**q, eq_inds=[8]).solve()


def test_plot():
    pytest.importorskip("plotly")
    p = MPQP(**random_mpqp(2))
    p.solve()
    assert len(p.plot_regions(show=False).data) == len(p.CRs)
    assert len(p.plot_solution(z_id=1, show=False).data) == len(p.CRs)
    q = random_mpqp(2, nth=3)
    p = MPQP(**q)
    p.solve()
    assert 0 < len(p.plot_regions(fix_ids=[1], fix_vals=np.array([0.5]), show=False).data) <= len(p.CRs)


def simple_problem():
    return dict(H=np.eye(2), f=np.zeros(2), F=np.array([[1, 0.5], [0, 1]]), A=np.array([[1.0, 0], [1, 1]]), b=np.ones(2),
                B=np.array([[0, 0], [0.1, 0]]), thmin=-3 * np.ones(2), thmax=3 * np.ones(2))


def test_only_simple_bounds():
    q = dict(simple_problem(), A=None, B=np.zeros((2, 2)))
    p = MPQP(**q, bl=-np.ones(2))
    p.solve()
    assert len(p.CRs) == 9
    for th in np.random.default_rng(0).uniform(-3, 3, (100, 2)):
        assert np.allclose(find_region(p, th).z @ np.append(th, 1), np.clip(-q['F'] @ th, -1, 1))


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("big", [1e30, np.inf])
def test_infinite_upper_bound(big, fixed):
    q = simple_problem()
    q['B'] = np.array([[0, 1.0], [0.1, 0.5]])
    if fixed:
        q['thmin'][1] = q['thmax'][1] = 0.7
    p = MPQP(**dict(q, b=np.full(2, big)), bl=-np.ones(2))
    p.solve()
    p_ref = MPQP(**dict(q, b=np.full(2, 1e3)), bl=-np.ones(2))
    p_ref.solve()
    assert len(p.CRs) == len(p_ref.CRs)
    for th in np.random.default_rng(0).uniform(q['thmin'], q['thmax'], (100, 2)):
        cr = find_region(p, th[:p.CRs[0].Ath.shape[1]])
        x = cr.z @ np.append(th[:cr.Ath.shape[1]], 1)
        assert np.all(q['A'] @ x >= -1 + q['B'] @ th - 1e-8)


def test_nan_is_rejected():
    q = simple_problem()
    q['f'][0] = np.nan
    with pytest.raises(ValueError):
        MPQP(**q).solve()


def test_keep_redundant_with_equality():
    q = random_mpqp(1)
    p = MPQP(**q, eq_inds=[2])
    p.solve({'store_dual': True, 'remove_redundant': False})
    assert check_kkt(q, p, eq=[2]) > 200


@pytest.mark.parametrize("scale", [1, 1e-4, 1e-8])
def test_small_hessian(scale):
    for seed in range(5):
        q = random_mpqp(seed)
        q['H'] = scale * q['H']
        q['A'] = np.vstack((q['A'], np.eye(3), -np.eye(3)))
        q['b'] = np.append(q['b'], 3 * np.ones(6))
        q['B'] = np.vstack((q['B'], np.zeros((6, 2))))
        p = MPQP(**q)
        p.solve({'store_dual': True})
        assert all(find_region(p, th) is not None for th in np.random.default_rng(0).uniform(-1.5, 2, (200, 2)))


def test_singular_hessian():
    n = 4
    for seed in [0, 1, 2, 3, 37, 42, 113]:  # (the last three have pivots that are positive because of rounding errors)
        q = random_mpqp(seed, n=n)
        M = np.random.default_rng(seed).standard_normal((n, n - 1))
        q['H'] = M @ M.T
        q['A'] = np.vstack((q['A'], np.eye(n), -np.eye(n)))
        q['b'] = np.append(q['b'], 3 * np.ones(2 * n))
        q['B'] = np.vstack((q['B'], np.zeros((2 * n, 2))))
        p = MPQP(**q)
        p.solve({'store_dual': True})
        assert check_kkt(q, p) == 300


@pytest.mark.parametrize("seed", [0, 6, 13, 23])
def test_stages_do_not_depend_on_units(seed):
    rng, N = np.random.default_rng(seed), 3
    Ad, Bd = np.eye(2) + 0.3 * rng.standard_normal((2, 2)), rng.standard_normal((2, 1))
    Ph = np.vstack([np.linalg.matrix_power(Ad, i + 1) for i in range(N)])
    G = np.block([[np.linalg.matrix_power(Ad, i - j) @ Bd if i >= j else np.zeros((2, 1)) for j in range(N)] for i in range(N)])
    A, B = np.vstack((np.eye(N), G[0::2])), np.vstack((np.zeros((N, 2)), -Ph[0::2]))
    n_regions = []
    for D in ([1, 1], [1e4, 1e-4], [1e-4, 1e4]):
        for kw in ({}, {'stage_ids': list(range(N)) * 2}):
            w = 2 / np.array(D)
            p = MPQP(G.T @ G + 0.1 * np.eye(N), np.zeros(N), G.T @ Ph * D, A, np.ones(2 * N), B * D, -w, w, bl=-np.ones(2 * N), **kw)
            p.solve()
            n_regions.append(len(p.CRs))
    assert len(set(n_regions)) == 1 and n_regions[0] > 5
