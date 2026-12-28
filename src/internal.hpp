#pragma once
#include "pdaqp.h"
#include <api.h> // DAQP
#include <utils.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace pdaqp {

using Vec = std::vector<double>;

// Matrix stored by columns
struct Mat {
    int r = 0, c = 0;
    Vec v;
    Mat() = default;
    Mat(int r, int c, double val = 0.0) : r(r), c(c), v(size_t(r) * c, val) {}
    double &operator()(int i, int j) { return v[size_t(j) * r + i]; }
    double operator()(int i, int j) const { return v[size_t(j) * r + i]; }
    double *col(int j) { return v.data() + size_t(j) * r; }
    const double *col(int j) const { return v.data() + size_t(j) * r; }
    void append_col(const double *x) { v.insert(v.end(), x, x + r); c++; }
};

inline double dot(const double *a, const double *b, int n) {
    double s = 0;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}
double norm2(const double *a, int n);

// Same roles as the structs with the same names in ParametricDAQP.jl
struct Region {
    std::vector<int> AS;
    Mat A; // nth x nc
    Vec b;
    Mat z;   // (nth+1) x n_out
    Mat lam; // (nth+1) x n_active
    Vec th;
};
// The original problem, but with one-sided constraints and without fixed parameters
struct QP {
    Mat H, F, A, B; // n x n, n x nth, m x n, m x nth
    Vec f, b;
    std::vector<char> is_equality;
    std::vector<int> bounds_table, out;
    int n() const { return H.r; }
    int m() const { return A.r; }
    int nth() const { return F.c; }
};
struct Theta { // A'th <= b, lb <= th <= ub
    Mat A; // nth x nc
    Vec b, lb, ub;
};
enum class Kind { LDP, VI, QP }; // H is positive definite, nonsymmetric, or singular (MPLDP, MPVI, and MPQP in Julia)
// Transformed problem, with parameters in [-1,1]. For LDP and VI: Mt'x <= d'[th;1], where the unconstrained solution is
// x = 0 (and the constraints are normalized for LDP). For QP, x are the original variables
struct Problem {
    Kind kind = Kind::LDP;
    int n = 0, m = 0, nth = 0;
    Mat K;      // LDP and VI: K(i,j) = a_j' H^-1 a_i, where a_i is the normal of constraint i (m x m)
    Mat Mt;     // Normals of the constraints (n x m)
    Mat HinvAt; // LDP and VI: n_out x m (transposed compared with Julia)
    Mat HinvF;  // Unconstrained solution, (nth+1) x n_out. (Zero for QP)
    Mat d;      // (nth+1) x m
    Mat H, F;   // QP and VI: n x n, QP: (nth+1) x n
    Mat G;      // (nth+n) x m: the constraints are G'[th;x] <= g for scaled original variables x. (Only used to test
    Vec g;      // feasibility, since it is better conditioned than Mt and d if H is small)
    int rank_deficiency = 0;
    Vec norm_factors;
    std::vector<char> is_equality;
    std::vector<int> bounds_table, out;
    Mat out_lims; // n_out x 2
};

using Clock = std::chrono::steady_clock;
inline double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

// Run f(k) for k = 0,...,nt-1 in parallel. An exception is rethrown in the calling thread. Fewer threads might be used
// => the work should be distributed dynamically
template <class F> void run_threads(int nt, F f) {
    std::exception_ptr error;
    std::mutex mtx;
    auto guarded = [&](int k) {
        try { f(k); } catch (...) { std::lock_guard<std::mutex> lock(mtx); if (!error) error = std::current_exception(); }
    };
    std::vector<std::thread> threads;
    try { for (int k = 1; k < nt; k++) threads.emplace_back(guarded, k); } catch (...) {}
    guarded(0);
    for (auto &t : threads) t.join();
    if (error) std::rethrow_exception(error);
}
inline int thread_count(int num_threads) {
    return num_threads > 0 ? num_threads : std::max(1, int(std::thread::hardware_concurrency()));
}

class Callback { // (only called from one thread, and at most every 50 ms)
    pdaqp_callback fn;
    void *data;
    Clock::time_point last = Clock::now();
public:
    Callback(pdaqp_callback fn, void *data) : fn(fn), data(data) {}
    bool stop(pdaqp_phase phase, long long n_done, long long n_pending) {
        if (!fn || seconds_since(last) < 0.05) return false;
        const bool stop = fn(phase, n_done, n_pending, data) != 0;
        last = Clock::now();
        return stop;
    }
};

// ---- linalg.cpp ----
// Upper triangular U such that S = U'U, stored in the upper part of S. Returns false if a pivot is not positive
bool cholesky(double *S, int n);
// As cholesky, but also returns false if S is singular up to rounding errors
bool cholesky_nonsingular(double *S, int n);
void solve_Ut(const Mat &U, double *x); // x <- U'\x
void solve_U(const Mat &U, double *x);  // x <- U\x
// X <- A\X (partial pivoting, A is overwritten). Returns det(A), or 0 (and X is then not valid) if A is singular
double solve_lu(Mat &A, Mat &X);
Mat transpose(const Mat &A);
Mat multiply(const Mat &A, const Mat &B);
// A = U diag(s) V' with s in descending order. (Columns of U that correspond to s = 0 are zero)
void svd(const Mat &A, Mat &U, Vec &s, Mat &V);
int matrix_rank(const Mat &A);
// A = Q [R; 0], where Q is square
void full_qr(const Mat &A, Mat &Q, Mat &R);

// Workspace for feasibility problems {x : a_k'x <= b_k}, where a_k are normalized. (Not movable: DAQP points to the data)
struct FeasWorkspace {
    DAQPWorkspace work{};
    Mat A;
    Vec b, blower;
    std::vector<int> sense;
    FeasWorkspace(int n, int mmax, double max_radius);
    ~FeasWorkspace();
    FeasWorkspace(const FeasWorkspace &) = delete;
    FeasWorkspace &operator=(const FeasWorkspace &) = delete;
    void reset() { daqp_deactivate_constraints(&work); reset_daqp_workspace(&work); }
    // First m constraints. A feasible point is available in point() if true
    bool is_feasible(int m);
    // As is_feasible, but false only if emptiness is proven (Farkas' lemma). Requires that the set is in [-1,1]^n
    bool is_nonempty(int m);
    const double *point() const { return work.u; }
    // Do the multipliers from the last solve prove that the set is empty? (eq: a constraint that is an equality)
    bool is_infeasibility_proven(int eq = -1) const;
};
// Returns false if some of the settings do not exist
bool set_daqp_settings(DAQPSettings &s, int n, const char *const *names, const double *values);
// Settings that are used for the classification of regions (see tree.cpp)
void set_tree_tolerances(FeasWorkspace &ws);

// QP/LP with rows a_k'x <= b_k stored in the columns of At. Persistent => can be solved for several senses
struct Model {
    DAQPWorkspace work{};
    DAQPProblem qp{};
    Mat At;
    Vec f, bu, bl, x, lam;
    std::vector<int> sense;
    Mat H; // stored by rows
    int setup_flag = 0;
    struct Extra {
        double primal_tol = 0, eps_prox = 0; // (0: default)
        const Vec *bl = nullptr;
        const Mat *H = nullptr;
        bool is_avi = false;
    };
    Model(const Mat &At, const Vec &bu, const Vec &f, const std::vector<int> &sense) : Model(At, bu, f, sense, Extra()) {}
    Model(const Mat &At, const Vec &bu, const Vec &f, const std::vector<int> &sense, const Extra &extra);
    ~Model();
    Model(const Model &) = delete;
    Model &operator=(const Model &) = delete;
    void update_sense(); // after sense has been changed
    int solve();
};
// min c'x s.t. At'x <= b
int solve_lp(const Vec &c, const Mat &At, const Vec &b, Vec &x);
struct Halfplanes { const Mat *A; const Vec *b; int m; }; // {x : a_i'x <= b_i, i < m}
// Radius (at most 1) of the largest ball in the intersection of the sets, where the halfplanes are normalized (NaN if the
// LP failed). x is the center, followed by the radius
double largest_ball(const std::vector<Halfplanes> &sets, Vec &x);

// ---- explorer.cpp ----
// Is a'th <= b violated for all -1 <= th <= 1?
inline bool is_box_infeasible(const double *a, double b, int nth) {
    double n1 = 0, n2 = 0;
    for (int l = 0; l < nth; l++) { n1 += std::fabs(a[l]); n2 += a[l] * a[l]; }
    return b + n1 < -1e-6 * std::sqrt(n2) - 1e-12;
}
// Tests if active sets are optimal
struct Explorer {
    struct Outcome { bool up, down, optimal; }; // Should subsets (up) and supersets (down) be explored?
    const Problem &p;
    const pdaqp_options &o;
    const int m, nth, m0; // m0: number of halfplanes for Theta (these are first in ws, followed by AS and IS)
    bool store_regions = true;
    FeasWorkspace ws;
    std::vector<int> AS, IS; // The candidate
    std::vector<Region> regions;
    long long n_lps = 0;

    Explorer(const Problem &p, const Theta &T, const pdaqp_options &o);
    // optimal is true if a region was added to regions (which only contains the active set if store_regions = false)
    Outcome test();
private:
    enum class Status { Ok, Up, Down };
    Vec U, norms;
    Mat x; // (QP)
    std::vector<int> is_redundant;
    Status compute_multipliers();
    Status compute_multipliers_qp();
    void compute_slack(int k);
    bool normalize(int i, double &norm_factor);
    bool is_low_rank() const;
    bool extract_region();
    void find_redundant(int mt);
};

// ---- solve.cpp ----
// Transform a problem to normalized parameters
pdaqp_status setup_problem(const QP &qp, const Theta &T, Problem &p, Vec &center, Vec &width);
// Returns false if the set is trivially empty
bool normalize_theta(const Theta &T, const Vec &center, const Vec &width, Theta &Tn);

// ---- stagewise.cpp ----
// Stages of the constraints A z <= b, and if they are nested (as in MPC). Stages start from 1 (0 if a constraint is zero)
bool detect_stages(const Mat &A, std::vector<int> &stage_ids);
constexpr int WORK_LIMIT = 100;
struct StagewiseResult { std::vector<Region> regions; int status = PDAQP_SOLVED; long long n_lps = 0, n_explored = 0; };
// Returns false if the method is not applicable. mirror: see mirrored_constraints (empty if the solution is not symmetric)
// (qp and T0 are the original problem, and p and T the normalized one)
bool stagewise(const QP &qp, const Theta &T0, const Problem &p, const Theta &T, const std::vector<int> &stage_ids,
               const pdaqp_options &o, std::vector<int> mirror, Clock::time_point t0, double max_work, StagewiseResult &out);
} // namespace pdaqp

namespace pdaqp {
// The parameters without the ones that are fixed (free_ids and fixed are empty if there are none)
struct ParameterMap {
    int n = 0; // including the fixed parameters
    std::vector<int> free_ids;
    Vec fixed;
    // Returns false if the data is invalid
    bool set(int n_parameters, const int *ids, const double *values, int nth);
    void expand(const Vec &th, double *full) const;
};
} // namespace pdaqp

// ---- lattice.cpp ----
namespace pdaqp {
// The value of an output: max_t min_{j in t} f_j (or min_t max_{j in t} f_j), where f_j is the law from feedback j
struct Lattice {
    bool is_minmax = false;
    std::vector<std::vector<int>> terms;
    std::vector<int> laws() const; // (sorted)
    bool operator<(const Lattice &o) const { return is_minmax != o.is_minmax ? is_minmax < o.is_minmax : terms < o.terms; }
    template <class Law> double evaluate(Law law) const {
        double v = is_minmax ? INFINITY : -INFINITY;
        for (const auto &t : terms) {
            double u = is_minmax ? -INFINITY : INFINITY;
            for (int j : t) u = is_minmax ? std::max(u, law(j)) : std::min(u, law(j));
            v = is_minmax ? std::min(v, u) : std::max(v, u);
        }
        return v;
    }
};
using Leaf = std::vector<Lattice>; // one for each output

class LatticeBuilder {
public:
    // Law j is from feedback j if j < (number of feedbacks), and otherwise from laws[j-(number of feedbacks)]
    struct Candidate { Leaf leaf; std::vector<Mat> laws; };
    // lims is empty if clipping is not used. (References are kept to all of the data)
    LatticeBuilder(const std::vector<Region> &CRs, std::vector<const Mat *> fbs, const std::vector<int> &fb_ids, const Mat &lims,
                   int max_laws, int max_rows, double tol, const Problem &p);
    // Try to find a lattice expression for each output that is correct in all of the regions, within the cell Ac'th <= bc.
    // points contains a known point in each region (or NULL). Can be called in parallel with different workspaces
    bool find_leaf(FeasWorkspace &ws, const std::vector<int> &regs, const Mat &Ac, const Vec &bc,
                   const std::vector<const double *> &points, Candidate &out) const;
    Leaf single_law_leaf(int f) const;
    // Laws (f*n_out+k) of a feedback that are not saturated, where equal laws have the same number
    const std::vector<int> &unsaturated_laws(int f) const { return free_laws[f]; }
private:
    struct TermSearch;
    const std::vector<Region> &CRs;
    const Problem &p;
    std::vector<const Mat *> fbs;
    const std::vector<int> &fb_ids;
    const Mat &lims;
    const int max_laws, max_rows;
    const double tol;
    const int nth, nz, nf;
    bool can_solve;
    std::vector<int> rep, side; // Output k is the same for f and rep_of(f,k). Is it saturated at the upper (1) or lower (-1) limit?
    std::vector<std::vector<int>> free_laws;
    const double *law(int f, int k) const { return fbs[f]->col(k); }
    int rep_of(int f, int k) const { return rep[size_t(f) * nz + k]; }
    int side_of(int f, int k) const { return side[size_t(f) * nz + k]; }
    bool is_same(const double *a, const double *b) const;
    bool solve_law(const Vec &th, Mat &z) const;
    int missing_law(std::vector<Mat> &laws, const Vec &x, const Vec &y, int k, double sgn) const;
};
// Order the laws in the leaves such that few are evaluated. leaf_points are the points (columns of points) in each leaf
void order_leaves(std::vector<Leaf> &leaves, const std::vector<std::vector<int>> &leaf_points, const Mat &points, const Mat &laws,
                  const Mat &lims, int nt);
Mat sample_parameters(const std::vector<Region> &CRs, int mirror_id, int nt, Vec &n_points);
} // namespace pdaqp

struct pdaqp_solution {
    pdaqp::Problem prob;
    std::vector<pdaqp::Region> regions;
    pdaqp::Vec scaling, center;
    pdaqp_info info{};
    std::vector<int> constraint_ids;
    pdaqp::ParameterMap params;
};

struct pdaqp_tree {
    int nth = 0, n_out = 0, depth = 0;
    pdaqp::Mat halfplanes, feedbacks; // feedbacks: (nth+1) x (n_out*n_feedbacks)
    std::vector<int> hp_list, children;
    pdaqp::Mat clipping;
    int mirror_id = -1;
    pdaqp::Vec center, out_center;
    int n_dual = 0;
    pdaqp::Mat duals; // (nth+1) x (n_dual*n_feedbacks)
    std::vector<int> hp_laws;
    pdaqp::Vec hp_amps;
    pdaqp::ParameterMap params;
    // Lattice expressions. If there are none, leaf i is feedback i
    std::vector<pdaqp::Leaf> leaves;
    std::vector<int> is_minmax, term_start, law_start, law_ids; // (see pdaqp_tree_data)
    int worst_case_rows = 0;
    int n_feedbacks() const { return feedbacks.c / n_out; }
    int n_leaves() const { return leaves.empty() ? n_feedbacks() : int(leaves.size()); }
    // Call when the tree is complete to set worst_case_rows and the arrays with the lattice expressions
    void finalize();
};

namespace pdaqp {
pdaqp_status solve(const pdaqp_problem &p, const pdaqp_theta &t, const pdaqp_options &o, pdaqp_solution &sol);
pdaqp_status build_tree(const pdaqp_solution &sol, const pdaqp_tree_options &o, pdaqp_tree &tree);
// Remove laws that do not correspond to the halfplane, e.g., since the feedbacks have been changed
void remove_invalid_laws(pdaqp_tree &tree);
void interior_point(Region &cr); // Compute cr.th
void certify_tree(const pdaqp_tree &tree, const pdaqp_solution &sol, double eps, double tol, int nt, pdaqp_certificate &cert, double *th, double *center);
pdaqp_status codegen(const pdaqp_tree &tree, const std::string &dir, const std::string &fname, const pdaqp_codegen_options &o);
}
