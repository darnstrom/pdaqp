import ctypes as ct
import weakref
from collections import namedtuple
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from . import _lib
from ._lib import D, I, lib
from .plot import plot

MPQPDATA = namedtuple('MPQPDATA', ['H', 'f', 'F', 'A', 'b', 'B', 'bounds_table', 'out_inds', 'eq_ids'])
TH = namedtuple('TH', ['lb', 'ub'])

STATUS = {0: 'Solved', 1: 'TimeLimitReached', 2: 'RegionLimitReached', 3: 'NoFeasibleParameter', 4: 'EmptyParameterRegion',
          5: 'Unbounded', 6: 'Interrupted'}


@dataclass
class CriticalRegion:
    """ The solution in {theta : Ath @ theta <= bth}, given by z @ (theta,1)

    Attributes:
        Ath, bth: the halfplanes that define the region
        z: the affine mapping to the solution (one row for each output)
        lam: the affine mapping to the dual variables of the constraints in AS (empty if store_dual is not used)
        AS: the active constraints
    """
    Ath: np.ndarray
    bth: np.ndarray
    z: np.ndarray
    lam: np.ndarray
    AS: np.ndarray


@dataclass
class SolutionInfo:
    status: str
    solve_time: float
    nCR: int
    nLPs: int
    nExplored: int
    used_stages: bool


@dataclass
class Certificate:
    """ The largest error of a binary search tree, which is attained at theta for the given output """
    max_error: float
    certified: bool
    theta: Optional[np.ndarray]
    output: Optional[int]
    region: Optional[int]


@dataclass
class Lattice:
    """ An output in a leaf node, given by the largest value over the terms of min(term @ (theta,1)), or, if is_minmax is
    true, by the smallest value over the terms of max(term @ (theta,1)). Each term is a matrix with one control law in each row
    """
    is_minmax: bool
    terms: List[np.ndarray]

    def evaluate(self, theta):
        th = np.append(theta, 1)
        if self.is_minmax:
            return min(np.max(term @ th) for term in self.terms)
        return max(np.min(term @ th) for term in self.terms)


@dataclass
class BSTNode:
    """ A node in a binary search tree

    Attributes:
        parent_id: id of a parent (subtrees are shared, so a node can have several parents)
        left_id: id of left child (corresponds to affine_mapping*(theta,-1) <= 0)
        right_id: id of right child (corresponds to affine_mapping*(theta,-1) > 0)
        affine_mapping: if leaf node maps (theta,1) -> solution,
            if not leaf node it defines the half plane that determines the branching
        lattice: one Lattice for each output, if the node is a leaf node in a tree with lattice expressions (affine_mapping is
            then only given if there is a single control law for each output)

    """
    parent_id: Optional[int] = None
    left_id: Optional[int] = None
    right_id: Optional[int] = None
    affine_mapping: Optional[np.ndarray] = None
    lattice: Optional[List[Lattice]] = None


def _array(ptr, shape):
    """ Copy of an array that is stored by columns, as an array where the order of the dimensions is reversed """
    if int(np.prod(shape)) == 0:
        return np.zeros(shape)
    return np.ctypeslib.as_array(ptr, shape=tuple(int(s) for s in shape)).copy()


def _free_ids(ptr, nth):
    return _array(ptr, (nth,)).astype(int) if ptr else np.arange(nth)


def _check(status):
    if status == -1:
        raise ValueError('The problem is not supported (H has to be positive semidefinite or nonsymmetric)')
    if status == -2:
        raise ValueError('Invalid input')
    if status == -3:
        raise RuntimeError('Error in libpdaqp')
    return status


def _cbytes(s):
    return None if s is None else s.encode()


class BinarySearchTree:
    """ A binary search tree for point location

    Attributes:
        nodes: list of nodes that comprise the tree
        depth: the depth of the tree
        leaf_ids: ids of nodes that are leaf nodes
        worst_case_rows: the largest number of half planes and control laws (one for each output) that are evaluated for any
            parameter, which dominates the evaluation time
        clipping: lower and upper limits of the outputs, which are clipped after the leaf node is evaluated (None if not used)
        mirror_id: if this is not None, the tree is for theta[mirror_id] >= center[mirror_id]. The solution for other
            parameters is 2*out_center - z(2*center-theta)
        free_ids: the parameters that are not fixed. The nodes, mirror_id, and center are for theta[free_ids], while the
            methods use all parameters (where the values of the fixed ones are ignored)
    """

    def __init__(self, handle, solution):
        self._handle, self._solution = handle, solution
        weakref.finalize(self, lib.pdaqp_free_tree, handle)
        d = _lib.TreeData()
        lib.pdaqp_get_tree(handle, ct.byref(d))
        N, nf, nth, self.worst_case_rows = d.n_nodes, d.n_feedbacks, d.nth, d.worst_case_rows
        self._has_lattice, n_leaves = d.n_leaves > 0, d.n_leaves or nf
        self.depth, self._n_out, self._n_dual, self._n_parameters = d.depth, d.n_out, d.n_dual, d.n_parameters
        self.free_ids = _free_ids(d.free_ids, nth)
        halfplanes = _array(d.halfplanes, (d.n_halfplanes, nth + 1))
        feedbacks = _array(d.feedbacks, (nf, d.n_out, nth + 1))
        self.clipping = _array(d.clipping, (2, d.n_out)) if d.clipping else None
        self.mirror_id = d.mirror_id if d.mirror_id >= 0 else None
        self.center = _array(d.center, (nth,)) if d.mirror_id >= 0 else None
        self.out_center = _array(d.out_center, (d.n_out,)) if d.mirror_id >= 0 else None

        # Internal nodes are followed by the leaf nodes (one per feedback if there are no lattice expressions)
        self.nodes = [BSTNode() for _ in range(N + n_leaves)]
        self.leaf_ids = list(range(N, N + n_leaves))
        for i in range(N):
            node = self.nodes[i]
            node.right_id, node.left_id = d.children[2 * i], d.children[2 * i + 1]
            node.affine_mapping = halfplanes[d.hp_list[i]]
            for c in (node.right_id, node.left_id):
                if self.nodes[c].parent_id is None:
                    self.nodes[c].parent_id = i
        for i in range(n_leaves):
            node = self.nodes[N + i]
            if not self._has_lattice:
                node.affine_mapping = feedbacks[i]
                continue
            node.lattice = []
            for k in range(d.n_out):
                e = i * d.n_out + k
                node.lattice.append(Lattice(bool(d.is_minmax[e]), [feedbacks[d.law_ids[d.law_start[t]:d.law_start[t + 1]], k]
                                                                   for t in range(d.term_start[e], d.term_start[e + 1])]))
            if all(len(out.terms) == 1 and len(out.terms[0]) == 1 for out in node.lattice):
                node.affine_mapping = np.vstack([out.terms[0] for out in node.lattice])

    def _evaluate(self, f, parameter, n):
        th = np.array(parameter, dtype=float).ravel()
        if len(th) != self._n_parameters:
            raise ValueError(f'The parameter should have {self._n_parameters} elements')
        out = np.zeros(n)
        f(self._handle, th.ctypes.data_as(D), out.ctypes.data_as(D))
        return out

    def evaluate(self, parameter):
        """ The solution for a given parameter """
        return self._evaluate(lib.pdaqp_evaluate_tree, parameter, self._n_out)

    def evaluate_dual(self, parameter):
        """ The dual variables for a given parameter (requires that the tree was built with dual=True) """
        if self._n_dual == 0:
            raise ValueError('The tree does not contain the dual variables')
        return self._evaluate(lib.pdaqp_evaluate_tree_dual, parameter, self._n_dual)

    def certify(self, tol=1e-6, eps=1e-8, num_threads=0):
        """ Compute the largest difference between the tree and the explicit solution.

        Sets that do not contain a ball with radius eps (for parameters that are scaled to [-1,1]) are ignored.
        If the tree uses clipping, the explicit solution is also clipped to the limits.
        """
        c, th = _lib.CertificateData(), np.zeros(self._n_parameters)
        _check(lib.pdaqp_certify_tree(self._handle, self._solution._handle, eps, tol, num_threads, ct.byref(c),
                                      th.ctypes.data_as(D), None))
        found = c.leaf >= 0
        return Certificate(c.max_error, bool(c.certified), th if found else None, c.output if found else None,
                           c.region if found else None)

    def codegen(self, dir="codegen", fname="pdaqp", float_type="float", c_float_store=None, int_type=None,
                compress=None, store_transpose=False, store_offset=False, reduce_parameters=None):
        """ Generates C-code for performing the pointlocation.

        The generated .c file contains data for the binary search and the function {fname}_evaluate(parameter,solution)
          "parameter" is the parameter theta (a pointer to a float array)
          "solution" is where the solution z is stored  (a pointer to a float array)
        If the tree contains the dual variables, the function is {fname}_evaluate(parameter,solution,dual)

        Args:
            dir: directory where the generated code should be stored.
            fname: name of the .c and .h files. Also serves as a prefix in the generated code.
            float_type: type of floating point number that is used in the C-code.
            c_float_store: type of floating point number for the stored data (defaults to float_type).
            int_type: type of integer that is used in the C-code (defaults to the smallest type that fits the tree).
            compress: use a compressed representation of the tree (defaults to if it reduces the memory).
            store_transpose: also store the transposed feedbacks (in {fname}_feedbacks_T).
            store_offset: store the position of the feedback that was used last in {fname}_feedback_offset.
            reduce_parameters: if the tree only depends on a few linear combinations of the parameters, compute these first
                and store the tree for them (defaults to if it reduces the memory and the worst-case time). This is not used
                together with store_transpose or store_offset.

        store_transpose and store_offset cannot be used for trees with lattice expressions.
        """
        if self._has_lattice and (store_transpose or store_offset):
            raise ValueError('store_transpose and store_offset are not supported for trees with lattice expressions')
        o = _lib.CodegenOptions(_cbytes(float_type), _cbytes(c_float_store), _cbytes(int_type),
                                -1 if compress is None else int(compress), int(store_transpose), int(store_offset),
                                -1 if reduce_parameters is None else int(reduce_parameters))
        status = lib.pdaqp_codegen(self._handle, str(dir).encode(), fname.encode(), ct.byref(o))
        if status == -3:
            raise OSError(f'The code could not be written to {dir}')
        if status == -2:
            raise ValueError('Invalid fname, or int_type is too small for the tree')


class _Solution:
    def __init__(self, handle):
        self._handle = handle
        weakref.finalize(self, lib.pdaqp_free_solution, handle)
        self._info = _lib.Info()
        lib.pdaqp_get_info(handle, ct.byref(self._info))

    def info(self):
        i = self._info
        return SolutionInfo(STATUS[i.status], i.solve_time, i.n_regions, i.n_lps, i.n_explored, bool(i.used_stages))

    def free_ids(self):
        return _free_ids(lib.pdaqp_get_free_ids(self._handle), self._info.nth)

    def constraint_ids(self):
        ids = lib.pdaqp_get_constraint_ids(self._handle)
        return _array(ids, (self._info.n_constraints,)) if ids else None

    def regions(self):
        """ The critical regions (in the original parameters) """
        nth, n_out, scaling, center = self._info.nth, self._info.n_out, D(), D()
        if self._info.n_regions == 0:
            return []
        lib.pdaqp_get_transform(self._handle, ct.byref(scaling), ct.byref(center))
        scaling, center = _array(scaling, (nth,)), _array(center, (nth,))

        def denormalize(X):
            X[:, :-1] *= scaling
            X[:, -1] -= X[:, :-1] @ center
            return X

        CRs, r = [], _lib.Region()
        for i in range(self._info.n_regions):
            lib.pdaqp_get_region(self._handle, i, ct.byref(r))
            A = _array(r.A, (r.nc, nth)) * scaling
            b = _array(r.b, (r.nc,)) + A @ center
            z = denormalize(_array(r.Z, (n_out, nth + 1)))
            lam = denormalize(_array(r.Lam, (r.n_active, nth + 1))) if r.Lam else np.zeros((0, nth + 1))
            CRs.append(CriticalRegion(A, b, z, lam, _array(r.active_set, (r.n_active,)).astype(int)))
        return CRs


class MPQP:
    """ A Multi-parametric quadratic program

    minimize_x  0.5 x' H x + (f + F theta)'x
    subject to  A x <= b + B theta

    The parameter theta is in the set
    TH0 defined by  thmin<= theta <=thmax

    Parameters with thmin == thmax are fixed, and are eliminated: the critical regions are given in theta[free_ids].
    Trees and generated code still use all parameters, but ignore the values of the fixed ones.

    If H is nonsymmetric, the affine variational inequality for the mapping H x + f + F theta is solved instead.
    LPs are given by H = 0. All indices start from zero.

    Args:
        H,f,F,A,b,B,thmin,thmax: see above.
        bounds_table: bounds_table[i] is a constraint that never is active together with constraint i (i if there is none).
        out_inds: ids of the elements in x that are outputs (defaults to all).
        eq_inds: ids of constraints that are equality constraints.
        bl: lower bounds, which gives the constraints bl + B theta <= A x <= b + B theta. If A has fewer rows than b, the
            first constraints are bounds on the first elements in x.
        soft_inds: ids of constraints that can be violated to a quadratic cost (see soft_weight in solve).
        stage_ids: the stage of each constraint (in MPC: the last control move that the constraint depends on). This
            only affects the solution time, and it is often detected automatically.
        Ath, bth: additional limits Ath @ theta <= bth.

    Attributes:
        mpQP: The problem data H,f,F,A,b,B that defines the mpQP
        TH0: The bounds thmin,thmax that defines the set of parameters of interest
        CRs: The critical regions that comprise the solution of the mpQP
        solution_info: Information from the solving process
        constraint_ids: The original constraint for each constraint that the active sets refer to, where i+len(b) is
            the lower bound of constraint i. Only used if there are lower bounds or soft constraints (None otherwise).
        free_ids: The parameters that are not fixed, which are the ones that the critical regions are given in
    """

    def __init__(self, H, f, F, A, b, B, thmin, thmax, bounds_table=None, out_inds=None, eq_inds=None, bl=None,
                 soft_inds=None, stage_ids=None, Ath=None, bth=None):
        self.mpQP = MPQPDATA(H, f, F, A, b, B, bounds_table, out_inds, eq_inds)
        self.TH0 = TH(thmin, thmax)
        self._extra = dict(bl=bl, soft_inds=soft_inds, stage_ids=stage_ids, Ath=Ath, bth=bth)
        self.CRs = None
        self.solution = None
        self.solution_info = None
        self.constraint_ids = None
        self.free_ids = None

    def solve(self, settings=None):
        """ Computes the explicit solution to the mpQP.

        The critical regions are stored in the variable CRs.
        Information from the solving process is stored in the variable solution_info,
        where solution_info.status is 'Solved' if the problem was solved.

        Args:
            settings: dictionary with, for example, region_limit, time_limit, store_dual, lowdim_tol, detect_stages,
                num_threads, soft_weight, single_soft, verbose, AS0, and daqp_settings (see pdaqp_options in pdaqp.h).
        """
        arrays = []  # (keeps the arrays alive until the problem has been solved)

        def ptr(x, shape, dtype=float, name=''):
            if x is None:
                return None
            x = np.array(x, dtype=np.float64 if dtype is float else np.intc)
            if len(shape) == 1:
                x = x.ravel()
            if x.size == 0 and 0 in shape:
                x = np.zeros(shape, dtype=x.dtype)
            if x.shape != tuple(shape):
                raise ValueError(f'{name} has the shape {x.shape}, but should have the shape {tuple(shape)}')
            arrays.append(np.asfortranarray(x))
            return arrays[-1].ctypes.data_as(D if dtype is float else I)

        def mask(ids, m, name):
            if ids is None:
                return None
            ids, x = np.array(ids, dtype=int).ravel(), np.zeros(m)
            if np.any((ids < 0) | (ids >= m)):
                raise ValueError(f'{name} contains constraints that do not exist')
            x[ids] = 1
            return ptr(x, (m,), int, name)

        q, e = self.mpQP, self._extra
        F = np.atleast_2d(np.array(q.F, dtype=float))
        n, nth = F.shape
        m = np.size(q.b)
        ms = m - (0 if q.A is None else np.shape(q.A)[0])
        out_inds = None if q.out_inds is None else np.array(q.out_inds, dtype=int).ravel()
        prob = _lib.Problem(
            n=n, m=m, nth=nth, H=ptr(q.H, (n, n), name='H'), f=ptr(q.f, (n,), name='f'), F=ptr(F, (n, nth), name='F'),
            A=ptr(q.A, (m - ms, n), name='A'), b=ptr(q.b, (m,), name='b'), B=ptr(q.B, (m, nth), name='B'),
            is_equality=mask(q.eq_ids, m, 'eq_inds'), bounds_table=ptr(q.bounds_table, (m,), int, 'bounds_table'),
            n_out=0 if out_inds is None else len(out_inds),
            out_inds=None if out_inds is None else ptr(out_inds, (len(out_inds),), int),
            bl=ptr(e['bl'], (m,), name='bl'), ms=ms, is_soft=mask(e['soft_inds'], m, 'soft_inds'),
            stage_ids=ptr(e['stage_ids'], (m,), int, 'stage_ids'))
        if ms > 0 and e['bl'] is None:
            raise ValueError('A has fewer rows than b')
        nc = 0 if e['bth'] is None else np.size(e['bth'])
        Ath = None if nc == 0 else np.atleast_2d(np.array(e['Ath'], dtype=float)).T  # (normals in the columns)
        theta = _lib.Theta(lb=ptr(self.TH0.lb, (nth,), name='thmin'), ub=ptr(self.TH0.ub, (nth,), name='thmax'), nc=nc,
                           A=ptr(Ath, (nth, nc), name='Ath'), b=None if nc == 0 else ptr(e['bth'], (nc,), name='bth'))

        o = _lib.Options()
        lib.pdaqp_default_options(ct.byref(o))
        settings = dict(settings or {})
        verbose, AS0 = settings.pop('verbose', 0), settings.pop('AS0', None)
        daqp_settings = settings.pop('daqp_settings', {})
        names = {name for name, _ in _lib.Options._fields_} - {'n_AS0', 'n_daqp_settings', 'daqp_setting_names',
                                                              'daqp_setting_values', 'callback', 'callback_data'}
        for key, value in settings.items():
            if key not in names:
                raise ValueError(f'{key} is not a valid setting')
            setattr(o, key, value if isinstance(getattr(o, key), float) else int(value))
        if AS0 is not None:
            o.n_AS0, o.AS0 = len(AS0), ptr(AS0, (len(AS0),), int)
        if daqp_settings:
            o.n_daqp_settings = len(daqp_settings)
            o.daqp_setting_names = (ct.c_char_p * len(daqp_settings))(*(key.encode() for key in daqp_settings))
            o.daqp_setting_values = ptr(list(daqp_settings.values()), (len(daqp_settings),))

        self.solution = self.solution_info = self.CRs = self.constraint_ids = self.free_ids = None
        handle = ct.c_void_p()
        with _lib.Interruptible(o, verbose):
            status = lib.pdaqp_solve(ct.byref(prob), ct.byref(theta), ct.byref(o), ct.byref(handle))
        _check(status)
        self.solution = _Solution(handle)
        self.solution_info = self.solution.info()
        self.constraint_ids = self.solution.constraint_ids()
        self.free_ids = self.solution.free_ids()
        self.CRs = self.solution.regions()

    def plot_regions(self, fix_ids=None, fix_vals=None, backend='plotly', show=True):
        """ A 2D plot of the critical regions of the solution to the mpQP (requires plotly).

        Args:
            fix_ids: ids of parameters to fix. Defaults to all ids except
              the first and second (of those with thmin < thmax).
            fix_vals: Corresponding values for the fixed parameters. Defaults to 0.
            backend: only plotly is supported.
            show: display the figure.

        Returns the figure.
        """
        return self._plot(None, fix_ids, fix_vals, backend, show)

    def plot_solution(self, z_id=0, fix_ids=None, fix_vals=None, backend='plotly', show=True):
        """ A 3D plot of component z_id of the solution to the mpQP (requires plotly).

        Args:
            z_id: id of the component of the solution to plot.
              Defaults to the first component
            fix_ids: ids of parameters to fix. Defaults to all ids except
              the first and second (of those with thmin < thmax).
            fix_vals: Corresponding values for the fixed parameters. Defaults to 0.
            backend: only plotly is supported.
            show: display the figure.

        Returns the figure.
        """
        return self._plot(z_id, fix_ids, fix_vals, backend, show)

    def _plot(self, z_id, fix_ids, fix_vals, backend, show):
        if backend != 'plotly':
            raise ValueError(f'The plotting backend {backend} is not supported (use plotly)')
        self._check_solved()
        fig = plot(self.CRs, out_id=z_id, fix_ids=fix_ids, fix_vals=fix_vals, free_ids=self.free_ids)
        if show and fig is not None:
            fig.show()
        return fig

    def _check_solved(self):
        if self.solution is None:
            raise RuntimeError('The problem has to be solved first')

    def _build_tree(self, verbose=0, **options):
        """ Returns None if the tree could not be built """
        self._check_solved()
        max_laws = options.pop('lattice', 0)
        options['lattice'] = 16 if max_laws is True else int(max_laws)
        if not 0 <= options['lattice'] <= 16:
            raise ValueError('lattice should be True, False, or the maximum number of control laws (at most 16)')
        if options['lattice'] and (options.get('dual') or options.get('max_error', 0) > 0):
            raise ValueError('lattice cannot be combined with dual or max_error')
        o = _lib.TreeOptions()
        lib.pdaqp_default_tree_options(ct.byref(o))
        for key, value in options.items():
            setattr(o, key, value)
        handle = ct.c_void_p()
        with _lib.Interruptible(o, verbose):
            status = lib.pdaqp_build_tree(self.solution._handle, ct.byref(o), ct.byref(handle))
        if status == -2 and o.dual:
            raise ValueError('The dual variables are not available (solve with the setting store_dual)')
        _check(status)
        return BinarySearchTree(handle, self.solution) if handle else None

    def build_tree(self, dual=False, clipping=False, symmetry=False, max_error=0.0, max_reals=1e12, num_threads=0, verbose=0,
                   lattice=False, max_rows=20):
        """ Forms a binary search tree.

        Args:
            dual: also include the dual variables (requires the setting store_dual when the problem is solved).
            clipping: clip the outputs to their limits after the leaf node is evaluated, which often gives smaller trees.
            symmetry: only consider half of the parameters if the solution is symmetric.
            max_error: allowed error in the outputs.
            max_reals: upper limit on the number of real numbers.
            lattice: allow several control laws in a leaf, which are combined with min and max (lattice expressions). This
                often requires significantly less memory, and gives fewer nodes. The number of control laws for each output in
                a leaf is at most 16, or lattice if this is an integer. The outputs can differ from the solution by,
                approximately, 1e-5, or by the change of the outputs when the parameters, scaled to [-1,1], are moved by 5e-8.
                Cannot be combined with dual or max_error.
            max_rows: with lattice, leaves are split if their depth + number of control laws exceeds this, to limit the
                worst-case evaluation time. (A target that might not be reached, see BinarySearchTree.worst_case_rows)
        """
        bst = self._build_tree(verbose, dual=int(dual), clipping=int(clipping), symmetry=int(symmetry), max_error=max_error,
                               max_reals=max_reals, num_threads=num_threads, lattice=lattice, max_rows=max_rows)
        if bst is None:
            raise RuntimeError(f'The tree could not be built (status: {self.solution_info.status}, or max_reals is reached)')
        return bst

    def codegen(self, dir="codegen", fname="pdaqp", float_type="float", c_float_store=None, int_type=None, max_reals=1e12,
                dual=False, clipping=False, store_transpose=False, store_offset=False, symmetry=None, max_error=0.0,
                compress=None, lattice=False, max_rows=20, reduce_parameters=None):
        """ Forms a binary search tree and generates C-code for performing the pointlocation.

        See build_tree and BinarySearchTree.codegen for the arguments. By default, symmetries are used if there are any.

        Returns 1 if the code was generated, and -1 if the tree could not be built.
        """
        if symmetry is None:
            symmetry = not store_offset  # (the offset would be for the feedback of the mirrored parameter)
        bst = self._build_tree(dual=int(dual), clipping=int(clipping), symmetry=int(symmetry), max_error=max_error,
                               max_reals=max_reals, lattice=lattice, max_rows=max_rows)
        if bst is None:
            return -1
        bst.codegen(dir=dir, fname=fname, float_type=float_type, c_float_store=c_float_store, int_type=int_type,
                    compress=compress, store_transpose=store_transpose, store_offset=store_offset,
                    reduce_parameters=reduce_parameters)
        return 1
