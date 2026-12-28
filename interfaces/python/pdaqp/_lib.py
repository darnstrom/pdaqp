"""Declarations of what is used from the C interface (see include/pdaqp.h)."""
import ctypes as ct
import os
import signal
import sys
import threading

ABI_VERSION = 2
D, I = ct.POINTER(ct.c_double), ct.POINTER(ct.c_int)
P = ct.c_void_p
CALLBACK = ct.CFUNCTYPE(ct.c_int, ct.c_int, ct.c_longlong, ct.c_longlong, P)


def _struct(name, **fields):
    return type(name, (ct.Structure,), {"_fields_": list(fields.items())})


Problem = _struct("Problem", n=ct.c_int, m=ct.c_int, nth=ct.c_int, H=D, f=D, F=D, A=D, b=D, B=D, is_equality=I, bounds_table=I,
                  n_out=ct.c_int, out_inds=I, bl=D, ms=ct.c_int, is_soft=I, stage_ids=I)
Theta = _struct("Theta", lb=D, ub=D, nc=ct.c_int, A=D, b=D)
Options = _struct(
    "Options", eps_zero=ct.c_double, lowdim_tol=ct.c_double, time_limit=ct.c_double, region_limit=ct.c_double,
    chunk_size=ct.c_int, remove_redundant=ct.c_int, store_dual=ct.c_int, postcheck_rank=ct.c_int, detect_stages=ct.c_int,
    use_symmetry=ct.c_int, num_threads=ct.c_int, soft_weight=ct.c_double, single_soft=ct.c_int, n_AS0=ct.c_int, AS0=I,
    n_daqp_settings=ct.c_int, daqp_setting_names=ct.POINTER(ct.c_char_p), daqp_setting_values=D, callback=CALLBACK,
    callback_data=P)
TreeOptions = _struct(
    "TreeOptions", hp_tol=ct.c_double, fb_tol=ct.c_double, max_error=ct.c_double, max_reals=ct.c_double, clipping=ct.c_int,
    symmetry=ct.c_int, n_candidates=ct.c_int, num_threads=ct.c_int, dual=ct.c_int, lattice=ct.c_int,
    max_rows=ct.c_int, callback=CALLBACK, callback_data=P)
Info = _struct(
    "Info", status=ct.c_int, solve_time=ct.c_double, total_time=ct.c_double, n_regions=ct.c_longlong,
    n_explored=ct.c_longlong, n_lps=ct.c_longlong, nth=ct.c_int, n_out=ct.c_int, symmetric=ct.c_int, n_constraints=ct.c_int,
    used_stages=ct.c_int, problem_type=ct.c_int, n_parameters=ct.c_int)
Region = _struct("Region", n_active=ct.c_int, nc=ct.c_int, active_set=I, A=D, b=D, Z=D, Lam=D, th=D)
TreeData = _struct(
    "TreeData", nth=ct.c_int, n_out=ct.c_int, n_halfplanes=ct.c_int, n_feedbacks=ct.c_int, n_nodes=ct.c_int, depth=ct.c_int,
    halfplanes=D, feedbacks=D, hp_list=I, children=I, clipping=D, mirror_id=ct.c_int, center=D, out_center=D,
    n_dual=ct.c_int, duals=D, hp_laws=I, hp_amps=D, n_parameters=ct.c_int, free_ids=I, fixed_values=D,
    n_leaves=ct.c_int, is_minmax=I, term_start=I, law_start=I, law_ids=I, worst_case_rows=ct.c_int)
CodegenOptions = _struct("CodegenOptions", float_type=ct.c_char_p, c_float_store=ct.c_char_p, int_type=ct.c_char_p,
                         compress=ct.c_int, store_transpose=ct.c_int, store_offset=ct.c_int, reduce_parameters=ct.c_int)
CertificateData = _struct(
    "CertificateData", max_error=ct.c_double, certified=ct.c_int, n_leaves=ct.c_longlong, n_pairs=ct.c_longlong,
    leaf=ct.c_int, output=ct.c_int, region=ct.c_longlong, radius=ct.c_double)


def _load():
    name = {"win32": "pdaqp.dll", "darwin": "libpdaqp.dylib"}.get(sys.platform, "libpdaqp.so")
    path = os.environ.get("PDAQP_LIBRARY") or os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
    lib = ct.CDLL(path)
    signatures = {
        "pdaqp_abi_version": (ct.c_int, []),
        "pdaqp_default_options": (None, [ct.POINTER(Options)]),
        "pdaqp_default_tree_options": (None, [ct.POINTER(TreeOptions)]),
        "pdaqp_default_codegen_options": (None, [ct.POINTER(CodegenOptions)]),
        "pdaqp_solve": (ct.c_int, [ct.POINTER(Problem), ct.POINTER(Theta), ct.POINTER(Options), ct.POINTER(P)]),
        "pdaqp_get_info": (None, [P, ct.POINTER(Info)]),
        "pdaqp_get_region": (ct.c_int, [P, ct.c_longlong, ct.POINTER(Region)]),
        "pdaqp_get_transform": (None, [P, ct.POINTER(D), ct.POINTER(D)]),
        "pdaqp_get_constraint_ids": (I, [P]),
        "pdaqp_get_free_ids": (I, [P]),
        "pdaqp_free_solution": (None, [P]),
        "pdaqp_build_tree": (ct.c_int, [P, ct.POINTER(TreeOptions), ct.POINTER(P)]),
        "pdaqp_get_tree": (None, [P, ct.POINTER(TreeData)]),
        "pdaqp_evaluate_tree": (None, [P, D, D]),
        "pdaqp_evaluate_tree_dual": (None, [P, D, D]),
        "pdaqp_certify_tree": (ct.c_int, [P, P, ct.c_double, ct.c_double, ct.c_int, ct.POINTER(CertificateData), D, D]),
        "pdaqp_codegen": (ct.c_int, [P, ct.c_char_p, ct.c_char_p, ct.POINTER(CodegenOptions)]),
        "pdaqp_free_tree": (None, [P]),
    }
    lib.pdaqp_abi_version.restype = ct.c_int
    if lib.pdaqp_abi_version() != ABI_VERSION:
        raise ImportError(f"{path} has another version of the interface than this package")
    for name, (restype, argtypes) in signatures.items():
        getattr(lib, name).restype = restype
        getattr(lib, name).argtypes = argtypes
    return lib


lib = _load()


class Interruptible:
    """Makes it possible to stop the library with Ctrl-C, and prints the progress if verbose > 0.

    An exception cannot be raised in the callback, so SIGINT is instead remembered, and sent again when the library is done.
    """

    def __init__(self, options, verbose):
        self.interrupted, self.verbose, self.previous = False, verbose, None
        options.callback = CALLBACK(self._callback)

    def _callback(self, phase, n_done, n_pending, data):
        if self.verbose > 0:
            name = ("regions", "active sets (stage)", "nodes")[phase]
            print(f"\r>> {name}: {n_done} | pending: {n_pending}       ", end="", flush=True)
        return int(self.interrupted)

    def _handler(self, signum, frame):
        self.interrupted = True

    def __enter__(self):
        if threading.current_thread() is threading.main_thread() and signal.getsignal(signal.SIGINT) is not None:
            self.previous = signal.signal(signal.SIGINT, self._handler)
        return self

    def __exit__(self, *_):
        if self.verbose > 0:
            print("\r" + 60 * " ", end="\r")
        if self.previous is not None:
            signal.signal(signal.SIGINT, self.previous)
            if self.interrupted:
                signal.raise_signal(signal.SIGINT)
