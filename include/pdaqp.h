/*
 * C interface for computing explicit solutions to multi-parametric QPs
 *
 *   min_z 0.5 z'Hz + (f + F th)'z   s.t.  A z <= b + B th,   th in Theta,
 *   Theta = {th : lb <= th <= ub, Ath' th <= bth}
 *
 * for building binary search trees for these solutions, and for generating C code that evaluates the trees.
 * If H is nonsymmetric, the affine variational inequality with the mapping Hz + f + F th is solved instead.
 *
 * All matrices are stored by columns (as in Julia, MATLAB, and Fortran-ordered numpy arrays), and all
 * indices start from zero. Pointers returned by the getters are owned by the solution/tree.
 */
#ifndef PDAQP_LIBRARY_H
#define PDAQP_LIBRARY_H

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && defined(PDAQP_BUILD)
#define PDAQP_API __declspec(dllexport)
#elif defined(__GNUC__)
#define PDAQP_API __attribute__((visibility("default")))
#else
#define PDAQP_API
#endif

/* Increased when the structs or the functions below are changed */
#define PDAQP_ABI_VERSION 2

typedef struct pdaqp_solution pdaqp_solution;
typedef struct pdaqp_tree pdaqp_tree;

typedef enum {
    PDAQP_SOLVED = 0,
    PDAQP_TIME_LIMIT = 1,
    PDAQP_REGION_LIMIT = 2,
    PDAQP_NO_FEASIBLE_PARAMETER = 3,
    PDAQP_EMPTY_PARAMETER_REGION = 4,
    PDAQP_UNBOUNDED = 5,
    PDAQP_INTERRUPTED = 6,    /* By the callback */
    PDAQP_UNSUPPORTED = -1,   /* E.g., too many constraints, or H is not positive semidefinite */
    PDAQP_INVALID_INPUT = -2,
    PDAQP_ERROR = -3          /* e.g., out of memory */
} pdaqp_status;

typedef enum { PDAQP_PHASE_SOLVE = 0, PDAQP_PHASE_STAGE = 1, PDAQP_PHASE_TREE = 2 } pdaqp_phase;
/* Called about 20 times per second, and only from the thread that called the library. The computations are stopped if
 * the return value is nonzero. n_done is the number of regions (or active sets for PDAQP_PHASE_STAGE, or nodes for
 * PDAQP_PHASE_TREE) that have been found, and n_pending is the size of the queue */
typedef int (*pdaqp_callback)(pdaqp_phase phase, long long n_done, long long n_pending, void *data);

typedef struct {
    int n, m, nth;          /* Number of variables, constraints, and parameters */
    const double *H;        /* n x n */
    const double *f;        /* n (NULL: zero) */
    const double *F;        /* n x nth */
    const double *A;        /* m x n */
    const double *b;        /* m */
    const double *B;        /* m x nth (NULL: zero) */
    const int *is_equality; /* m (NULL: only inequalities) */
    const int *bounds_table;/* m, constraint that cannot be active at the same time as i (i itself if none, or NULL) */
    int n_out;              /* Number of outputs (0: all variables) */
    const int *out_inds;    /* n_out, variables that are outputs */
    /* Optional: constraints bl + B th <= [z(1:ms); A z] <= b + B th, where A is (m-ms) x n. Such problems are transformed
     * into one-sided constraints, and active sets then refer to these (see pdaqp_get_constraint_ids) */
    const double *bl;       /* m (NULL: no lower bounds). Bounds with a magnitude above 1e20 are ignored */
    int ms;                 /* Number of simple bounds */
    const int *is_soft;     /* m, constraints that are softened with slack variables (NULL: none) */
    const int *stage_ids;   /* m, the stage of each constraint (NULL: detected). Only affects the solution time. In MPC,
                               this should be the last control move that the constraint depends on */
} pdaqp_problem;

typedef struct {
    const double *lb, *ub;  /* nth */
    int nc;                 /* Number of additional halfplanes */
    const double *A;        /* nth x nc (normals in the columns) */
    const double *b;        /* nc */
} pdaqp_theta;

typedef struct {
    double eps_zero;        /* 1e-12 */
    double lowdim_tol;      /* 1e-12: regions with a smaller radius are discarded (0: keep all) */
    double time_limit;      /* 1e5 [s] */
    double region_limit;    /* 1e12 */
    int chunk_size;         /* 1000 */
    int remove_redundant;   /* 1 */
    int store_dual;         /* 0 */
    int postcheck_rank;     /* 1 */
    int detect_stages;      /* 1: exploit stages if stage_ids is not given (gives fewer regions if a limit is reached) */
    int use_symmetry;       /* 1: only compute half of the solution when stages are used, if it is symmetric */
    int num_threads;        /* 0: one for each core. (Only used when stages are exploited) */
    double soft_weight;     /* 1e6: quadratic penalty for the slack variables of soft constraints */
    int single_soft;        /* 0: one slack variable for each soft constraint, 1: one for all of them */
    int n_AS0;              /* -1: computed */
    const int *AS0;         /* n_AS0, optimal active set for some parameter (disables the use of stages) */
    int n_daqp_settings;    /* 0. Settings of DAQP when candidate active sets are tested */
    const char *const *daqp_setting_names; /* E.g., "sing_tol" (the names in DAQPSettings) */
    const double *daqp_setting_values;
    pdaqp_callback callback;/* NULL */
    void *callback_data;
} pdaqp_options;

typedef struct {
    double hp_tol;          /* 1e-8 */
    double fb_tol;          /* 1e-5 */
    double max_error;       /* 0 */
    double max_reals;       /* 1e12 */
    int clipping;           /* -1: if the outputs have limits, 0: no, 1: yes */
    int symmetry;           /* -1: if the symmetry is relative to the origin, 0: no, 1: if symmetric */
    int n_candidates;       /* 20 */
    int num_threads;        /* 0: one for each core. (The tree does not depend on the number of threads) */
    int dual;               /* 0, 1: the tree also gives the dual variables (requires store_dual, and disables
                               clipping, symmetry, max_error, and lattice) */
    int lattice;            /* 0. Maximum number of control laws (at most 16) for each output in a leaf, where the laws are
                               combined with min and max. This often gives trees that require less memory. The outputs can
                               differ from the solution by, approximately, fb_tol, or by the change of the outputs when the
                               normalized parameters are moved by 5e-8 (relevant for laws with high gains). 0: a leaf
                               always is a feedback. Not used if max_error > 0 */
    int max_rows;           /* 20: leaves with lattice expressions are split if depth + number of laws is more than this, to
                               limit the worst-case evaluation time (might not be reached, see worst_case_rows) */
    pdaqp_callback callback;/* NULL */
    void *callback_data;
} pdaqp_tree_options;

typedef struct {
    pdaqp_status status;
    double solve_time;      /* Exploration */
    double total_time;      /* Including the setup */
    long long n_regions, n_explored, n_lps;
    int nth, n_out;         /* nth: number of free parameters (parameters with lb = ub are fixed, and are eliminated) */
    int symmetric;
    int n_constraints;      /* Number of (one-sided) constraints */
    int used_stages;
    int problem_type;       /* 0: H is positive definite, 1: H is singular, 2: variational inequality */
    int n_parameters;       /* Including the fixed parameters */
} pdaqp_info;

typedef struct {            /* {th : A'th <= b}, z = Z'[th;1], lam = Lam'[th;1] */
    int n_active, nc;
    const int *active_set;  /* n_active (sorted) */
    const double *A;        /* nth x nc */
    const double *b;        /* nc */
    const double *Z;        /* (nth+1) x n_out */
    const double *Lam;      /* (nth+1) x n_active (NULL if the dual is not stored) */
    const double *th;       /* nth, a point in the region */
} pdaqp_critical_region;

/* What is needed for building and certifying trees */
typedef struct {
    int nth, n_out, n_constraints;
    const double *scaling, *center; /* nth: the regions are given in the parameters scaling.*(th-center) */
    const double *out_limits;       /* n_out x 2 (NULL: no limits) */
    const double *out_center;       /* n_out, if z(th)-out_center only changes sign when th-center does (NULL: otherwise) */
    long long n_regions;
    const pdaqp_critical_region *regions;
    /* Only if some parameters are fixed (0 and NULL otherwise) */
    int n_parameters;               /* Including the fixed parameters */
    const int *free_ids;            /* nth: the parameters that are not fixed */
    const double *fixed_values;     /* n_parameters: values of the fixed parameters (other elements are not used) */
} pdaqp_solution_data;

typedef struct {
    int nth, n_out, n_halfplanes, n_feedbacks, n_nodes, depth;
    const double *halfplanes; /* (nth+1) x n_halfplanes: [a;b] for a'th <= b */
    const double *feedbacks;  /* (nth+1) x n_out x n_feedbacks */
    const int *hp_list;       /* n_nodes: halfplane of each internal node */
    const int *children;      /* 2 x n_nodes: child if a'th > b, and otherwise. Child c >= n_nodes is feedback c-n_nodes (or
                                 leaf c-n_nodes if n_leaves > 0) */
    const double *clipping;   /* n_out x 2 (NULL if clipping is not used) */
    int mirror_id;            /* k >= 0: the tree is for th[k] >= center[k], and z(th) = 2 out_center - z(2 center-th) */
    const double *center;     /* nth (NULL if mirror_id < 0) */
    const double *out_center; /* n_out (NULL if mirror_id < 0) */
    int n_dual;               /* Number of dual variables (0 if these are not included) */
    const double *duals;      /* (nth+1) x n_dual x n_feedbacks */
    const int *hp_laws;       /* 2 x n_halfplanes: halfplane h is law hp_laws[0,h] <= law hp_laws[1,h] (-1: not given by
                                 laws). Law f*n_out+k is output k of feedback f, followed by the lower, and then the
                                 upper, limits of the outputs */
    const double *hp_amps;    /* n_halfplanes: sensitivity to rounding errors in the laws */
    int n_parameters;         /* See pdaqp_solution_data. All other data is for the nth free parameters */
    const int *free_ids;
    const double *fixed_values;
    /* Lattice expressions (only if n_leaves > 0). With e = i*n_out+k, output k in leaf i is max_t min_j z_j, or
     * min_t max_j z_j if is_minmax[e], for the terms term_start[e] <= t < term_start[e+1]. Here, z_j is output k of the
     * feedbacks law_ids[j] with law_start[t] <= j < law_start[t+1]. (These are clipped afterwards if clipping is used) */
    int n_leaves;             /* 0: each leaf is a feedback */
    const int *is_minmax;     /* n_out*n_leaves */
    const int *term_start;    /* n_out*n_leaves+1 */
    const int *law_start;     /* (number of terms)+1 */
    const int *law_ids;
    int worst_case_rows;      /* Largest number of halfplanes and control laws (one for each output) that are evaluated, which
                                 dominates the evaluation time. (Not used in pdaqp_create_tree) */
} pdaqp_tree_data;

typedef struct {
    const char *float_type;    /* "float" */
    const char *c_float_store; /* NULL: float_type. Type that is used to store the data */
    const char *int_type;      /* NULL: the smallest type that fits */
    int compress;              /* -1: if it reduces the memory, 0: no, 1: yes */
    int store_transpose;       /* 0 (has to be 0 for trees with lattice expressions) */
    int store_offset;          /* 0 (has to be 0 for trees with lattice expressions) */
    int reduce_parameters;     /* If the tree only depends on a few linear combinations of the parameters: compute these first,
                                  and store the tree for them. -1: if it reduces the memory and the time, 0: no, 1: if
                                  possible. Not used if store_transpose or store_offset is used (for their layouts) */
} pdaqp_codegen_options;

typedef struct {
    double max_error;       /* Largest error of the tree */
    int certified;          /* max_error <= tol */
    long long n_leaves, n_pairs;
    int leaf, output;       /* Where the error is max_error (-1 if there are no errors) */
    long long region;
    double radius;          /* Radius of the intersection of the leaf and the region (in normalized parameters, NaN if unknown) */
} pdaqp_certificate;

PDAQP_API int pdaqp_abi_version(void); /* PDAQP_ABI_VERSION for the library */
PDAQP_API void pdaqp_default_options(pdaqp_options *opts);
PDAQP_API void pdaqp_default_tree_options(pdaqp_tree_options *opts);

/* opts can be NULL. *sol is always set if the status is >= 0, and should be freed with pdaqp_free_solution */
PDAQP_API pdaqp_status pdaqp_solve(const pdaqp_problem *prob, const pdaqp_theta *theta,
        const pdaqp_options *opts, pdaqp_solution **sol);
/* Create a solution from data, which is copied. (th in the regions can be NULL) */
PDAQP_API pdaqp_status pdaqp_create_solution(const pdaqp_solution_data *data, pdaqp_solution **sol);
PDAQP_API void pdaqp_get_info(const pdaqp_solution *sol, pdaqp_info *info);
/* Regions are given in the parameters scaling.*(th-center), which are in [-1,1] */
PDAQP_API int pdaqp_get_region(const pdaqp_solution *sol, long long i, pdaqp_critical_region *region);
PDAQP_API void pdaqp_get_transform(const pdaqp_solution *sol, const double **scaling, const double **center);
/* The nth parameters that are not fixed, which are the parameters that the regions are given in. NULL if none are fixed */
PDAQP_API const int *pdaqp_get_free_ids(const pdaqp_solution *sol);
/* Limits of the outputs: n_out x 2 (+-1e30 if there is no limit) */
PDAQP_API const double *pdaqp_get_output_limits(const pdaqp_solution *sol);
/* For problems with bl, ms, or is_soft: the original constraint i (i+m if it is the lower bound) of each constraint.
 * NULL otherwise, since the constraints then are the original ones */
PDAQP_API const int *pdaqp_get_constraint_ids(const pdaqp_solution *sol);
PDAQP_API void pdaqp_free_solution(pdaqp_solution *sol);

PDAQP_API pdaqp_status pdaqp_build_tree(const pdaqp_solution *sol, const pdaqp_tree_options *opts, pdaqp_tree **tree);
/* Create a tree from data, which is copied. The data can, e.g., be from pdaqp_get_tree with modified feedbacks. (depth is
 * not used, hp_laws and hp_amps can be NULL, and laws that do not correspond to the halfplanes are ignored) */
PDAQP_API pdaqp_status pdaqp_create_tree(const pdaqp_tree_data *data, pdaqp_tree **tree);
PDAQP_API void pdaqp_get_tree(const pdaqp_tree *tree, pdaqp_tree_data *data);
/* th contains all parameters, also the fixed ones (their values are not used, since the tree is only valid for lb = ub) */
PDAQP_API void pdaqp_evaluate_tree(const pdaqp_tree *tree, const double *th, double *z);
PDAQP_API void pdaqp_evaluate_tree_dual(const pdaqp_tree *tree, const double *th, double *lam);
/* The largest error of the tree over all regions, except for sets with a radius (in normalized parameters) below eps
 * (recommended: 1e-8). If the tree uses clipping, the solution in the regions is also clipped. th (n_parameters, or NULL)
 * is set to the parameter with the largest error, and center (n_parameters, or NULL) to the center of the largest ball in
 * the intersection of the leaf and the region */
PDAQP_API pdaqp_status pdaqp_certify_tree(const pdaqp_tree *tree, const pdaqp_solution *sol, double eps, double tol,
        int num_threads, pdaqp_certificate *cert, double *th, double *center);
PDAQP_API void pdaqp_default_codegen_options(pdaqp_codegen_options *opts);
/* Generates dir/fname.c, dir/fname.h and dir/example.c, with the function fname_evaluate(parameter,solution) */
PDAQP_API pdaqp_status pdaqp_codegen(const pdaqp_tree *tree, const char *dir, const char *fname, const pdaqp_codegen_options *opts);
PDAQP_API void pdaqp_free_tree(pdaqp_tree *tree);

#ifdef __cplusplus
}
#endif
#endif
