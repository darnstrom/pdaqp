/* Gateway between MATLAB/Octave and the C interface (include/pdaqp.h). It is called from pdaqp.m and pdaqp_tree.m, which
 * check the dimensions and the types. Indices are converted here, i.e., they start from 1 in MATLAB. */
#include "mex.h"
#include "pdaqp.h"
#include <cstdint>
#include <cstring>

/* ------------------------------------------------ Input ------------------------------------------------ */
template <class T> static T *get_ptr(const mxArray *a) {
    if (!mxIsUint64(a) || mxGetNumberOfElements(a) != 1) mexErrMsgIdAndTxt("pdaqp:input", "Invalid handle");
    return reinterpret_cast<T *>(static_cast<uintptr_t>(*static_cast<uint64_t *>(mxGetData(a))));
}
/* NULL if the field is missing or empty */
static const mxArray *field(const mxArray *s, const char *name) {
    const mxArray *a = mxGetField(s, 0, name);
    return a && !mxIsEmpty(a) ? a : nullptr;
}
static const double *get_reals(const mxArray *s, const char *name) {
    const mxArray *a = field(s, name);
    if (a && (!mxIsDouble(a) || mxIsComplex(a) || mxIsSparse(a)))
        mexErrMsgIdAndTxt("pdaqp:input", "%s should be a full real matrix of doubles", name);
    return a ? mxGetPr(a) : nullptr;
}
static const int *get_ints(const mxArray *s, const char *name) {
    const mxArray *a = field(s, name);
    if (a && !mxIsInt32(a)) mexErrMsgIdAndTxt("pdaqp:input", "%s should be int32", name);
    return a ? static_cast<const int *>(mxGetData(a)) : nullptr;
}
static int get_dim(const mxArray *s, const char *name) {
    const mxArray *a = field(s, name);
    return a ? int(mxGetScalar(a)) : 0;
}
static void set(const mxArray *s, const char *name, int &x) { if (const mxArray *a = field(s, name)) x = int(mxGetScalar(a)); }
static void set(const mxArray *s, const char *name, double &x) { if (const mxArray *a = field(s, name)) x = mxGetScalar(a); }
/* (freed automatically when the MEX function returns) */
static const char *get_string(const mxArray *s, const char *name) {
    const mxArray *a = field(s, name);
    return a ? mxArrayToString(a) : nullptr;
}

/* ------------------------------------------------ Output ----------------------------------------------- */
static mxArray *handle(void *p) {
    mxArray *a = mxCreateNumericMatrix(1, 1, mxUINT64_CLASS, mxREAL);
    *static_cast<uint64_t *>(mxGetData(a)) = p ? uint64_t(reinterpret_cast<uintptr_t>(p)) : 0;
    if (p) mexLock(); /* The library has to remain loaded as long as there are solutions and trees */
    return a;
}
static mxArray *matrix(const double *x, size_t m, size_t n) {
    mxArray *a = mxCreateDoubleMatrix(m, n, mxREAL);
    if (x && m * n > 0) std::memcpy(mxGetPr(a), x, m * n * sizeof(double));
    return a;
}
static mxArray *transposed(const double *x, size_t m, size_t n) { /* x is m x n */
    mxArray *a = mxCreateDoubleMatrix(n, m, mxREAL);
    double *y = mxGetPr(a);
    for (size_t j = 0; j < n; j++) for (size_t i = 0; i < m; i++) y[j + i * n] = x[i + j * m];
    return a;
}
static mxArray *indices(const int *x, size_t m, size_t n) {
    mxArray *a = mxCreateDoubleMatrix(m, n, mxREAL);
    double *y = mxGetPr(a);
    for (size_t i = 0; i < m * n; i++) y[i] = x[i] + 1;
    return a;
}
static void add(mxArray *s, const char *name, mxArray *x, size_t i = 0) {
    int f = mxGetFieldNumber(s, name);
    if (f < 0) f = mxAddField(s, name);
    mxSetFieldByNumber(s, i, f, x);
}
static void add(mxArray *s, const char *name, double x) { add(s, name, mxCreateDoubleScalar(x)); }
static void check(pdaqp_status status) {
    if (status == PDAQP_UNSUPPORTED)
        mexErrMsgIdAndTxt("pdaqp:unsupported", "The problem is not supported (H has to be positive semidefinite or nonsymmetric)");
    if (status == PDAQP_INVALID_INPUT) mexErrMsgIdAndTxt("pdaqp:input", "Invalid input");
    if (status == PDAQP_ERROR) mexErrMsgIdAndTxt("pdaqp:error", "Error in the library, or the files could not be written");
}

/* The parameters that are not fixed (all if ids is NULL) */
static mxArray *free_ids(const int *ids, int nth) {
    mxArray *a = mxCreateDoubleMatrix(nth, 1, mxREAL);
    for (int i = 0; i < nth; i++) mxGetPr(a)[i] = 1 + (ids ? ids[i] : i);
    return a;
}

/* ----------------------------------------------- Commands ---------------------------------------------- */
/* [handle, info, constraint_ids, free_ids] = pdaqpmex('solve', problem, settings) */
static void solve(int nlhs, mxArray **plhs, const mxArray **prhs) {
    const mxArray *p = prhs[0], *s = prhs[1];
    pdaqp_problem q = {};
    q.n = get_dim(p, "n"); q.m = get_dim(p, "m"); q.nth = get_dim(p, "nth"); q.ms = get_dim(p, "ms");
    q.H = get_reals(p, "H"); q.f = get_reals(p, "f"); q.F = get_reals(p, "F");
    q.A = get_reals(p, "A"); q.b = get_reals(p, "b"); q.B = get_reals(p, "B"); q.bl = get_reals(p, "bl");
    q.is_equality = get_ints(p, "is_equality"); q.is_soft = get_ints(p, "is_soft");
    q.bounds_table = get_ints(p, "bounds_table"); q.stage_ids = get_ints(p, "stage_ids");
    q.n_out = get_dim(p, "n_out"); q.out_inds = get_ints(p, "out_inds");
    pdaqp_theta theta = {};
    theta.lb = get_reals(p, "thmin"); theta.ub = get_reals(p, "thmax");
    theta.nc = get_dim(p, "nc"); theta.A = get_reals(p, "Ath"); theta.b = get_reals(p, "bth");

    pdaqp_options o;
    pdaqp_default_options(&o);
    set(s, "eps_zero", o.eps_zero); set(s, "lowdim_tol", o.lowdim_tol); set(s, "time_limit", o.time_limit);
    set(s, "region_limit", o.region_limit); set(s, "chunk_size", o.chunk_size);
    set(s, "remove_redundant", o.remove_redundant); set(s, "store_dual", o.store_dual);
    set(s, "postcheck_rank", o.postcheck_rank); set(s, "detect_stages", o.detect_stages);
    set(s, "use_symmetry", o.use_symmetry); set(s, "num_threads", o.num_threads);
    set(s, "soft_weight", o.soft_weight); set(s, "single_soft", o.single_soft);

    pdaqp_solution *sol = nullptr;
    check(pdaqp_solve(&q, &theta, &o, &sol));
    pdaqp_info info;
    pdaqp_get_info(sol, &info);
    plhs[0] = handle(sol);
    if (nlhs > 1) {
        static const char *names[] = {"Solved", "TimeLimitReached", "RegionLimitReached", "NoFeasibleParameter",
                                      "EmptyParameterRegion", "Unbounded", "Interrupted"};
        mxArray *a = plhs[1] = mxCreateStructMatrix(1, 1, 0, nullptr);
        add(a, "status", mxCreateString(names[info.status]));
        add(a, "solve_time", info.solve_time); add(a, "nCR", double(info.n_regions));
        add(a, "nLPs", double(info.n_lps)); add(a, "nExplored", double(info.n_explored));
        add(a, "used_stages", mxCreateLogicalScalar(info.used_stages != 0));
    }
    if (nlhs > 2) {
        const int *ids = pdaqp_get_constraint_ids(sol);
        plhs[2] = ids ? indices(ids, info.n_constraints, 1) : mxCreateDoubleMatrix(0, 0, mxREAL);
    }
    if (nlhs > 3) plhs[3] = free_ids(pdaqp_get_free_ids(sol), info.nth);
}

/* CRs = pdaqpmex('regions', solution), with the regions in the original parameters */
static mxArray *regions(const pdaqp_solution *sol) {
    pdaqp_info info;
    const double *scaling, *center;
    pdaqp_get_info(sol, &info);
    pdaqp_get_transform(sol, &scaling, &center);
    const char *names[] = {"Ath", "bth", "z", "lam", "AS"};
    mxArray *CRs = mxCreateStructMatrix(size_t(info.n_regions), 1, 5, names);
    const size_t nth = size_t(info.nth);
    /* X is m x (nth+1), and gives X*[scaling.*(th-center);1] */
    auto denormalize = [&](mxArray *a, size_t m) {
        double *X = mxGetPr(a);
        for (size_t j = 0; j < nth; j++)
            for (size_t i = 0; i < m; i++) { X[i + j * m] *= scaling[j]; X[i + nth * m] -= X[i + j * m] * center[j]; }
        return a;
    };
    for (long long k = 0; k < info.n_regions; k++) {
        pdaqp_critical_region r;
        pdaqp_get_region(sol, k, &r);
        mxArray *A = transposed(r.A, nth, r.nc), *b = matrix(r.b, r.nc, 1);
        double *a = mxGetPr(A), *bi = mxGetPr(b);
        for (size_t j = 0; j < nth; j++)
            for (int i = 0; i < r.nc; i++) { a[i + j * r.nc] *= scaling[j]; bi[i] += a[i + j * r.nc] * center[j]; }
        add(CRs, "Ath", A, k); add(CRs, "bth", b, k);
        add(CRs, "z", denormalize(transposed(r.Z, nth + 1, info.n_out), info.n_out), k);
        add(CRs, "lam", r.Lam ? denormalize(transposed(r.Lam, nth + 1, r.n_active), r.n_active)
                              : mxCreateDoubleMatrix(0, nth + 1, mxREAL), k);
        add(CRs, "AS", indices(r.active_set, r.n_active, 1), k);
    }
    return CRs;
}

/* handle = pdaqpmex('build_tree', solution, options). The handle is zero if the tree could not be built */
static mxArray *build_tree(const pdaqp_solution *sol, const mxArray *s) {
    pdaqp_tree_options o;
    pdaqp_default_tree_options(&o);
    o.clipping = o.symmetry = 0;
    set(s, "hp_tol", o.hp_tol); set(s, "fb_tol", o.fb_tol); set(s, "max_error", o.max_error); set(s, "max_reals", o.max_reals);
    set(s, "clipping", o.clipping); set(s, "symmetry", o.symmetry); set(s, "n_candidates", o.n_candidates);
    set(s, "num_threads", o.num_threads); set(s, "dual", o.dual); set(s, "lattice", o.lattice); set(s, "max_rows", o.max_rows);
    if (o.lattice < 0 || o.lattice > 16 || (o.lattice > 0 && (o.dual || o.max_error > 0))) // (ignored by the library with dual or max_error)
        mexErrMsgIdAndTxt("pdaqp:input", "lattice should be at most 16, and cannot be combined with dual or max_error");
    pdaqp_tree *tree = nullptr;
    const pdaqp_status status = pdaqp_build_tree(sol, &o, &tree);
    if (status == PDAQP_INVALID_INPUT && o.dual)
        mexErrMsgIdAndTxt("pdaqp:input", "The dual variables are not available (solve with the setting store_dual)");
    check(status);
    return handle(tree);
}

/* data = pdaqpmex('tree', tree) */
static mxArray *tree_data(const pdaqp_tree *tree) {
    pdaqp_tree_data d;
    pdaqp_get_tree(tree, &d);
    mxArray *a = mxCreateStructMatrix(1, 1, 0, nullptr);
    add(a, "nth", d.nth); add(a, "n_out", d.n_out); add(a, "n_dual", d.n_dual); add(a, "depth", d.depth);
    add(a, "halfplanes", transposed(d.halfplanes, d.nth + 1, d.n_halfplanes));
    mxArray *fbs = mxCreateCellMatrix(d.n_feedbacks, 1);
    for (int i = 0; i < d.n_feedbacks; i++)
        mxSetCell(fbs, i, transposed(d.feedbacks + size_t(i) * (d.nth + 1) * d.n_out, d.nth + 1, d.n_out));
    add(a, "feedbacks", fbs);
    add(a, "hp_list", indices(d.hp_list, d.n_nodes, 1));
    add(a, "children", indices(d.children, 2, d.n_nodes));
    add(a, "clipping", matrix(d.clipping, d.clipping ? d.n_out : 0, d.clipping ? 2 : 0));
    add(a, "mirror_id", d.mirror_id >= 0 ? mxCreateDoubleScalar(d.mirror_id + 1) : mxCreateDoubleMatrix(0, 0, mxREAL));
    add(a, "center", matrix(d.center, d.center ? d.nth : 0, d.center ? 1 : 0));
    add(a, "out_center", matrix(d.out_center, d.out_center ? d.n_out : 0, d.out_center ? 1 : 0));
    add(a, "free_ids", free_ids(d.free_ids, d.nth));
    add(a, "worst_case_rows", d.worst_case_rows);
    const char *names[] = {"is_minmax", "terms"}; // leaves(i,k) is output k in leaf i
    mxArray *leaves = mxCreateStructMatrix(d.n_leaves, d.n_out, 2, names);
    for (int i = 0; i < d.n_leaves; i++)
        for (int k = 0; k < d.n_out; k++) {
            const int e = i * d.n_out + k, n_terms = d.term_start[e + 1] - d.term_start[e];
            mxArray *terms = mxCreateCellMatrix(n_terms, 1);
            for (int t = 0; t < n_terms; t++) {
                const int *law = d.law_ids + d.law_start[d.term_start[e] + t];
                const int n_laws = d.law_start[d.term_start[e] + t + 1] - d.law_start[d.term_start[e] + t];
                mxArray *x = mxCreateDoubleMatrix(n_laws, d.nth + 1, mxREAL);
                for (int j = 0; j < n_laws; j++)
                    for (int l = 0; l <= d.nth; l++)
                        mxGetPr(x)[l * n_laws + j] = d.feedbacks[(size_t(law[j]) * d.n_out + k) * (d.nth + 1) + l];
                mxSetCell(terms, t, x);
            }
            mxSetField(leaves, k * d.n_leaves + i, "is_minmax", mxCreateLogicalScalar(d.is_minmax[e] != 0));
            mxSetField(leaves, k * d.n_leaves + i, "terms", terms);
        }
    add(a, "leaves", leaves);
    return a;
}

/* Z = pdaqpmex('evaluate', tree, TH), with one parameter in each column */
static mxArray *evaluate(const pdaqp_tree *tree, const mxArray *th, bool dual) {
    pdaqp_tree_data d;
    pdaqp_get_tree(tree, &d);
    if (!mxIsDouble(th) || mxIsComplex(th) || mxIsSparse(th) || mxGetM(th) != size_t(d.n_parameters))
        mexErrMsgIdAndTxt("pdaqp:input", "The parameter should be a real vector with %d elements", d.n_parameters);
    if (dual && d.n_dual == 0) mexErrMsgIdAndTxt("pdaqp:input", "The tree does not contain the dual variables");
    const size_t n = dual ? d.n_dual : d.n_out, N = mxGetN(th);
    mxArray *a = mxCreateDoubleMatrix(n, N, mxREAL);
    for (size_t i = 0; i < N; i++)
        (dual ? pdaqp_evaluate_tree_dual : pdaqp_evaluate_tree)(tree, mxGetPr(th) + i * d.n_parameters, mxGetPr(a) + i * n);
    return a;
}

/* certificate = pdaqpmex('certify', tree, solution, eps, tol, num_threads) */
static mxArray *certify(const mxArray **prhs) {
    const pdaqp_tree *tree = get_ptr<pdaqp_tree>(prhs[0]);
    pdaqp_tree_data d;
    pdaqp_get_tree(tree, &d);
    pdaqp_certificate c;
    mxArray *th = mxCreateDoubleMatrix(d.n_parameters, 1, mxREAL);
    check(pdaqp_certify_tree(tree, get_ptr<pdaqp_solution>(prhs[1]), mxGetScalar(prhs[2]), mxGetScalar(prhs[3]),
                             int(mxGetScalar(prhs[4])), &c, mxGetPr(th), nullptr));
    const bool found = c.leaf >= 0;
    mxArray *a = mxCreateStructMatrix(1, 1, 0, nullptr);
    add(a, "max_error", c.max_error); add(a, "certified", mxCreateLogicalScalar(c.certified != 0));
    add(a, "theta", found ? th : mxCreateDoubleMatrix(0, 0, mxREAL));
    add(a, "output", found ? mxCreateDoubleScalar(c.output + 1) : mxCreateDoubleMatrix(0, 0, mxREAL));
    add(a, "region", found ? mxCreateDoubleScalar(double(c.region + 1)) : mxCreateDoubleMatrix(0, 0, mxREAL));
    return a;
}

/* pdaqpmex('codegen', tree, options) */
static void codegen(const pdaqp_tree *tree, const mxArray *s) {
    pdaqp_codegen_options o;
    pdaqp_default_codegen_options(&o);
    if (const char *x = get_string(s, "float_type")) o.float_type = x;
    if (const char *x = get_string(s, "c_float_store")) o.c_float_store = x;
    if (const char *x = get_string(s, "int_type")) o.int_type = x;
    set(s, "compress", o.compress); set(s, "store_transpose", o.store_transpose); set(s, "store_offset", o.store_offset);
    set(s, "reduce_parameters", o.reduce_parameters);
    pdaqp_tree_data d;
    pdaqp_get_tree(tree, &d);
    if (d.n_leaves > 0 && (o.store_transpose || o.store_offset))
        mexErrMsgIdAndTxt("pdaqp:input", "store_transpose and store_offset are not supported for trees with lattice expressions");
    check(pdaqp_codegen(tree, get_string(s, "dir"), get_string(s, "fname"), &o));
}

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[]) {
    char cmd[32] = "";
    if (nrhs > 0) mxGetString(prhs[0], cmd, sizeof(cmd));
    auto is = [&](const char *name, int n_args) { return !std::strcmp(cmd, name) && nrhs == n_args + 1; };
    if (is("solve", 2)) solve(nlhs, plhs, prhs + 1);
    else if (is("regions", 1)) plhs[0] = regions(get_ptr<pdaqp_solution>(prhs[1]));
    else if (is("build_tree", 2)) plhs[0] = build_tree(get_ptr<pdaqp_solution>(prhs[1]), prhs[2]);
    else if (is("tree", 1)) plhs[0] = tree_data(get_ptr<pdaqp_tree>(prhs[1]));
    else if (is("evaluate", 2)) plhs[0] = evaluate(get_ptr<pdaqp_tree>(prhs[1]), prhs[2], false);
    else if (is("evaluate_dual", 2)) plhs[0] = evaluate(get_ptr<pdaqp_tree>(prhs[1]), prhs[2], true);
    else if (is("certify", 5)) plhs[0] = certify(prhs + 1);
    else if (is("codegen", 2)) codegen(get_ptr<pdaqp_tree>(prhs[1]), prhs[2]);
    else if (is("free_solution", 1)) { pdaqp_free_solution(get_ptr<pdaqp_solution>(prhs[1])); mexUnlock(); }
    else if (is("free_tree", 1)) { pdaqp_free_tree(get_ptr<pdaqp_tree>(prhs[1])); mexUnlock(); }
    else mexErrMsgIdAndTxt("pdaqp:input", "Unknown command, or wrong number of arguments");
}
