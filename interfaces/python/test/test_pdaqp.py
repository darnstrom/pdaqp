"""Tests that check the solution with the KKT conditions, and that trees and generated code agree with the solution."""
import ctypes
import shutil
import subprocess

import numpy as np
import pytest

from pdaqp import MPQP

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
