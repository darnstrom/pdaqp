// Stage-wise exploration (port of stagewise.jl, where the idea is described in more detail)
//
// Partition the variables according to the stages: z = (z_1,...,z_N). The k:th tail problem is the mpQP in (z_k,...,z_N)
// that has (th,z_1,...,z_{k-1}) as parameters. An optimal active set of tail problem k consists of constraints that enter
// at stage k ("head") and an optimal active set of tail problem k+1. The active sets are, hence, built from the last stage
// to the first by combining heads with the active sets from the previous tail.
#include "internal.hpp"
#include <atomic>
#include <iterator>
#include <numeric>
#include <unordered_map>

namespace pdaqp {
namespace {
using Ints = std::vector<int>;

struct IntsHash {
    size_t operator()(const Ints &v) const {
        uint64_t h = 0x9E3779B97F4A7C15ull;
        for (int x : v) { h = (h ^ uint64_t(x)) * 0xBF58476D1CE4E5B9ull; h ^= h >> 32; }
        return size_t(h);
    }
};

// Stages of the variables (the lowest stage of the constraints that they are part of), and stages of the constraints (the
// highest stage of the variables that are part of them). Any stage_ids give a valid partition
void get_stages(const Mat &A, const Ints &stage_ids, Ints &var_stages, Ints &con_stages) {
    const int m = A.r, n = A.c;
    Vec tol(m, 0.0);
    for (int j = 0; j < n; j++) for (int i = 0; i < m; i++) tol[i] = std::max(tol[i], 1e-10 * std::fabs(A(i, j)));
    var_stages.assign(n, *std::max_element(stage_ids.begin(), stage_ids.end()));
    for (int j = 0; j < n; j++)
        for (int i = 0; i < m; i++) if (std::fabs(A(i, j)) > tol[i]) var_stages[j] = std::min(var_stages[j], stage_ids[i]);
    Ints levels = var_stages;
    std::sort(levels.begin(), levels.end());
    levels.erase(std::unique(levels.begin(), levels.end()), levels.end());
    for (int &s : var_stages) s = 1 + int(std::lower_bound(levels.begin(), levels.end(), s) - levels.begin());
    con_stages.assign(m, 0);
    for (int j = 0; j < n; j++)
        for (int i = 0; i < m; i++) if (std::fabs(A(i, j)) > tol[i]) con_stages[i] = std::max(con_stages[i], var_stages[j]);
}

// min c'(th,z) subject to (some of) the constraints, th in Theta, and bounds on z. NaN if the setup fails
struct LiftedLP {
    const QP &qp;
    const Theta &T;
    Vec zlb, zub;
    LiftedLP(const QP &qp, const Theta &T) : qp(qp), T(T), zlb(qp.n(), -1e30), zub(qp.n(), 1e30) {}
    double operator()(const Vec &c, const Ints &rows) const {
        const int nth = qp.nth(), n = qp.n(), N = nth + n, nr = int(rows.size()), nc = T.A.c;
        Mat At(N, N + nr + nc);
        Vec bu(At.c), bl(At.c, -1e30);
        for (int i = 0; i < N; i++) {
            At(i, i) = 1;
            bu[i] = i < nth ? T.ub[i] : zub[i - nth];
            bl[i] = i < nth ? T.lb[i] : zlb[i - nth];
        }
        for (int k = 0; k < nr; k++) {
            double *a = At.col(N + k);
            for (int l = 0; l < nth; l++) a[l] = -qp.B(rows[k], l);
            for (int j = 0; j < n; j++) a[nth + j] = qp.A(rows[k], j);
            bu[N + k] = qp.b[rows[k]];
        }
        for (int k = 0; k < nc; k++) { std::copy_n(T.A.col(k), nth, At.col(N + nr + k)); bu[N + nr + k] = T.b[k]; }
        Model::Extra extra;
        extra.primal_tol = 1e-9; extra.bl = &bl;
        Model lp(At, bu, c, {}, extra);
        if (lp.setup_flag < 0) return NAN;
        return lp.solve() == DAQP_EXIT_OPTIMAL ? dot(c.data(), lp.x.data(), N) : -INFINITY;
    }
};

// Upper bounds on slack variables at the optimum, where a slack is only part of the objective through its square and only
// relaxes constraints: s = the largest violation <= the largest possible violation
void bound_slacks(LiftedLP &lp) {
    const QP &q = lp.qp;
    const int m = q.m(), n = q.n(), nth = q.nth();
    Vec bounds(n, NAN), c(nth + n);
    for (int j = 0; j < n; j++) {
        const double *a = q.A.col(j);
        bool is_slack = q.f[j] == 0 && *std::max_element(a, a + m) <= 0 && *std::min_element(a, a + m) < 0;
        for (int l = 0; l < nth && is_slack; l++) is_slack = q.F(j, l) == 0;
        for (int i = 0; i < n && is_slack; i++) is_slack = i == j || (q.H(i, j) == 0 && q.H(j, i) == 0);
        if (!is_slack) continue;
        Ints hard;
        for (int i = 0; i < m; i++) if (a[i] == 0) hard.push_back(i);
        bounds[j] = 0;
        for (int i = 0; i < m; i++) {
            if (a[i] == 0) continue;
            for (int l = 0; l < nth; l++) c[l] = q.B(i, l);
            for (int k = 0; k < n; k++) c[nth + k] = k == j ? 0.0 : -q.A(i, k);
            const double u = -(lp(c, hard) + q.b[i]) / -a[i];
            bounds[j] = std::isnan(u) ? INFINITY : std::max(bounds[j], u);
        }
    }
    for (int j = 0; j < n; j++) if (!std::isnan(bounds[j])) { lp.zlb[j] = 0; lp.zub[j] = std::min(bounds[j], 1e30); }
}

using LowerBound = std::function<double(const Vec &)>;
Vec row(const Mat &A, int i, double s = 1) {
    Vec v(A.c);
    for (int j = 0; j < A.c; j++) v[j] = s * A(i, j);
    return v;
}
Mat select(const Mat &A, const Ints &rows) {
    Mat B(int(rows.size()), A.c);
    for (int j = 0; j < A.c; j++) for (int i = 0; i < B.r; i++) B(i, j) = A(rows[i], j);
    return B;
}

// Select rows of K (with full column rank) that are a basis and that have small variations, given by lower_bound, which
// computes min v'p over the possible parameters p. K is replaced by all (distinct) normalized rows, with bounds lb and ub
Ints select_rows(Mat &K, const LowerBound &lower_bound, Vec &lb, Vec &ub) {
    const int r = K.c;
    Vec norms(K.r);
    for (int i = 0; i < K.r; i++) norms[i] = norm2(row(K, i).data(), r);
    const double max_norm = *std::max_element(norms.begin(), norms.end());
    Mat Kt(r, 0); // distinct rows
    for (int i = 0; i < K.r; i++) {
        if (!(norms[i] > 1e-6 * max_norm)) continue;
        Vec v = row(K, i);
        const double big = *std::max_element(v.begin(), v.end(), [](double a, double b) { return std::fabs(a) < std::fabs(b); });
        for (double &x : v) x /= big > 0 ? norms[i] : -norms[i]; // (opposite rows become copies)
        bool is_copy = false;
        for (int j = 0; j < Kt.c && !is_copy; j++) {
            is_copy = true;
            for (int l = 0; l < r && is_copy; l++) is_copy = std::fabs(Kt(l, j) - v[l]) <= 1e-9;
        }
        if (!is_copy) Kt.append_col(v.data());
    }
    K = transpose(Kt);
    lb.resize(K.r); ub.resize(K.r);
    for (int i = 0; i < K.r; i++) { lb[i] = lower_bound(row(K, i)); ub[i] = -lower_bound(row(K, i, -1)); }
    Ints ids;
    Mat R = Kt; // the part of the rows that is orthogonal to the selected rows
    for (int k = 0; k < r; k++) {
        int best = 0;
        double val = -1;
        for (int i = 0; i < R.c; i++) {
            const double x = norm2(R.col(i), r) / std::max(ub[i] - lb[i], 1e-9);
            if (x > val) { val = x; best = i; }
        }
        ids.push_back(best);
        Vec e(R.col(best), R.col(best) + r);
        const double s = norm2(e.data(), r);
        for (double &x : e) x /= s;
        for (int i = 0; i < R.c; i++) {
            const double a = dot(R.col(i), e.data(), r);
            for (int l = 0; l < r; l++) R(l, i) -= a * e[l];
        }
    }
    return ids;
}

// Tail problem: the variables in J are optimized, and the variables in P are parameters. The parameters (th,z_P) are
// reduced to the linear combinations V'(th,z_P) that the problem depends on, with bounds from LPs. Returns false if these
// are unbounded
bool tail_problem(const LiftedLP &lp, const Ints &J, const Ints &P, const Ints &rows, QP &tail, Theta &Tt) {
    const QP &q = lp.qp;
    const int nth = q.nth(), nJ = int(J.size()), nP = int(P.size()), nr = int(rows.size());
    Mat FB(nJ + nr, nth + nP), U, Vall; // [F; B]
    for (int k = 0; k < nth + nP; k++) {
        for (int i = 0; i < nJ; i++) FB(i, k) = k < nth ? q.F(J[i], k) : q.H(J[i], P[k - nth]);
        for (int i = 0; i < nr; i++) FB(nJ + i, k) = k < nth ? q.B(rows[i], k) : -q.A(rows[i], P[k - nth]);
    }
    Vec s;
    svd(FB, U, s, Vall);
    Mat V(nth + nP, 0);
    for (int k = 0; k < Vall.c; k++) if (s[k] > 1e-9 * std::max(s[0], 1e-12)) V.append_col(Vall.col(k));
    const int r = V.c;
    if (r == 0) return false;
    Ints all(q.m());
    std::iota(all.begin(), all.end(), 0);
    auto lower_bound = [&](const double *v) { // min v'(th,z_P)
        Vec c(nth + q.n(), 0.0);
        std::copy_n(v, nth, c.begin());
        for (int k = 0; k < nP; k++) c[nth + P[k]] = v[nth + k];
        return lp(c, all);
    };
    Vec lb(r), ub(r);
    for (int k = 0; k < r; k++) {
        lb[k] = lower_bound(V.col(k));
        Vec v(V.col(k), V.col(k) + V.r);
        for (double &x : v) x = -x;
        ub[k] = -lower_bound(v.data());
        if (!(std::fabs(lb[k]) < 1e15) || !(std::fabs(ub[k]) < 1e15)) return false;
    }

    // Use other linear combinations if these give a tighter box (more candidates can then be discarded directly)
    Mat K = multiply(FB, V);
    Vec lbK, ubK;
    const Ints ids = select_rows(K, [&](const Vec &v) {
        Mat vm(r, 1);
        vm.v = v;
        return lower_bound(multiply(V, vm).v.data());
    }, lbK, ubK);
    Mat Tt_lu = transpose(select(K, ids)), Vt = transpose(V), Kt = transpose(K); // X = V/T <=> T'X' = V'
    Mat both(r, Vt.c + Kt.c);
    std::copy(Vt.v.begin(), Vt.v.end(), both.v.begin());
    std::copy(Kt.v.begin(), Kt.v.end(), both.v.begin() + Vt.v.size());
    const double det = std::fabs(solve_lu(Tt_lu, both));
    double size_new = -std::log(det), size_old = 0;
    for (int k = 0; k < r; k++) {
        size_new += std::log(std::max(ubK[ids[k]] - lbK[ids[k]], 1e-9));
        size_old += std::log(std::max(ub[k] - lb[k], 1e-9));
    }
    if (det > 0 && size_new < size_old) {
        std::copy_n(both.v.begin(), Vt.v.size(), Vt.v.begin());
        std::copy(both.v.begin() + Vt.v.size(), both.v.end(), Kt.v.begin());
        V = transpose(Vt); K = transpose(Kt);
        for (int k = 0; k < r; k++) { lb[k] = lbK[ids[k]]; ub[k] = ubK[ids[k]]; }
    }
    const Mat FBV = multiply(FB, V);
    tail = QP();
    tail.H = Mat(nJ, nJ); tail.A = Mat(nr, nJ); tail.F = Mat(nJ, r); tail.B = Mat(nr, r);
    for (int j = 0; j < nJ; j++) {
        for (int i = 0; i < nJ; i++) tail.H(i, j) = q.H(J[i], J[j]);
        for (int i = 0; i < nr; i++) tail.A(i, j) = q.A(rows[i], J[j]);
        tail.f.push_back(q.f[J[j]]);
    }
    for (int k = 0; k < r; k++) {
        std::copy_n(FBV.col(k), nJ, tail.F.col(k));
        std::copy_n(FBV.col(k) + nJ, nr, tail.B.col(k));
    }
    for (int i : rows) tail.b.push_back(q.b[i]);
    tail.is_equality.assign(nr, 0);
    tail.bounds_table.resize(nr);
    std::iota(tail.bounds_table.begin(), tail.bounds_table.end(), 0);

    // Also limit the parameters with the bounds on K*p that are tighter than what is given by the box
    auto margin = [](double l, double u) { return 1e-6 * std::max(u - l, 1e-3); };
    Tt = Theta();
    Tt.A.r = r;
    for (double sgn : {1.0, -1.0})
        for (int i = 0; i < K.r; i++) {
            double mid = 0, width = 0;
            for (int k = 0; k < r; k++) { mid += K(i, k) * (lb[k] + ub[k]) / 2; width += std::fabs(K(i, k)) * (ub[k] - lb[k]) / 2; }
            const double limit = sgn > 0 ? ubK[i] : -lbK[i];
            if (!(limit < sgn * mid + 0.999 * width)) continue;
            Tt.A.append_col(row(K, i, sgn).data());
            Tt.b.push_back(limit + margin(lbK[i], ubK[i]));
        }
    for (int k = 0; k < r; k++) {
        Tt.lb.push_back(lb[k] - margin(lb[k], ub[k]));
        Tt.ub.push_back(ub[k] + margin(lb[k], ub[k]));
    }
    return true;
}

// Sets with at most nmax linearly independent rows of A (ordered by size)
std::vector<Ints> head_sets(const Mat &A, int nmax) {
    std::vector<Ints> heads{{}}, current{{}};
    for (int k = 1; k <= std::min(nmax, A.r); k++) {
        std::vector<Ints> next;
        for (const Ints &s : current)
            for (int i = s.empty() ? 0 : s.back() + 1; i < A.r; i++) {
                Ints e = s;
                e.push_back(i);
                if (matrix_rank(select(A, e)) == k) next.push_back(std::move(e));
            }
        current = std::move(next);
        heads.insert(heads.end(), current.begin(), current.end());
    }
    return heads;
}

struct ActiveSet { Ints AS, touching; }; // touching: constraints that AS can be degenerate with

// Constraints that are linearly dependent on the active constraints and that are active somewhere in the region that was
// last tested. Such constraints can be active together with AS in the next problem (which has more variables)
// (At contains the normalized normals of the constraints)
Ints touching_rows(Explorer &ex, const Mat &At, const std::vector<char> &never_active) {
    Ints rows;
    if (ex.AS.empty() || ex.IS.empty()) return rows;
    const int n = At.r, nth = ex.nth, na = int(ex.AS.size());
    Mat Aa(n, 0), U, V;
    for (int i : ex.AS) Aa.append_col(At.col(i));
    Vec s;
    svd(Aa, U, s, V);
    Vec e(n);
    for (size_t k = 0; k < ex.IS.size(); k++) {
        const int id = ex.IS[k], i = ex.m0 + na + int(k);
        if (never_active[id]) continue;
        std::copy_n(At.col(id), n, e.begin());
        for (int j = 0; j < U.c; j++) {
            if (!(s[j] > 1e-10 * s[0])) continue;
            const double a = dot(U.col(j), At.col(id), n);
            for (int l = 0; l < n; l++) e[l] -= a * U(l, j);
        }
        if (norm2(e.data(), n) > 1e-9) continue;
        double *a = ex.ws.A.col(i);
        const double b = ex.ws.b[i];
        if (ex.ws.sense[i] == DAQP_IMMUTABLE) { // (constant slack)
            if (b <= 1e-9) rows.push_back(id);
            continue;
        }
        // Is there a point in the region (without constraint i) where a'th >= b?
        for (int l = 0; l < nth; l++) a[l] = -a[l];
        ex.ws.b[i] = -b + 1e-9;
        if (!is_box_infeasible(a, ex.ws.b[i], nth)) {
            if (ex.ws.is_feasible(ex.m0 + ex.m)) rows.push_back(id);
            ex.n_lps++;
        }
        for (int l = 0; l < nth; l++) a[l] = -a[l];
        ex.ws.b[i] = b;
    }
    return rows;
}

// X <- X/S for a small positive definite S. Returns false if S is singular
bool solve_posdef(Mat &X, Mat &S) {
    const int n = S.r;
    for (int k = 0; k < n; k++) {
        if (!(S(k, k) > 1e-14)) return false;
        for (int j = 0; j < n; j++) {
            if (j == k) continue;
            const double c = S(k, j) / S(k, k);
            for (int i = 0; i < n; i++) S(i, j) -= c * S(i, k);
            for (int i = 0; i < X.r; i++) X(i, j) -= c * X(i, k);
        }
    }
    for (int k = 0; k < n; k++) for (int i = 0; i < X.r; i++) X(i, k) /= S(k, k);
    return true;
}

// Find the heads for which the active set tail + head is optimal in a region. (These regions are stored in ex.regions).
// The tail is only factorized once, and its multipliers are updated for each head to discard most candidates directly.
void test_heads(std::vector<ActiveSet> &found, Explorer &ex, const Ints &tail, const std::vector<Ints> &heads, size_t n_heads,
                const Ints &hrows, const Mat *At, const std::vector<char> &never_active) {
    const Problem &p = ex.p;
    const int nt = int(tail.size()), nh = int(hrows.size()), nth = p.nth;
    Mat U(nt, nt), KinvK(nt, nh), L0t(nt, nth + 1), S(nh, nh), dh(nth + 1, nh);
    for (int j = 0; j < nt; j++) for (int i = 0; i <= j; i++) U(i, j) = p.K(tail[i], tail[j]);
    if (!cholesky(U.v.data(), nt)) return; // LICQ is violated
    for (int j = 0; j < nh; j++) {
        for (int i = 0; i < nt; i++) KinvK(i, j) = p.K(tail[i], hrows[j]);
        solve_Ut(U, KinvK.col(j)); solve_U(U, KinvK.col(j));
        std::copy_n(p.d.col(hrows[j]), nth + 1, dh.col(j));
        for (int k = 0; k < nt; k++) for (int l = 0; l <= nth; l++) dh(l, j) -= p.d(l, tail[k]) * KinvK(k, j);
        for (int i = 0; i < nh; i++) {
            S(i, j) = p.K(hrows[i], hrows[j]);
            for (int k = 0; k < nt; k++) S(i, j) -= p.K(hrows[i], tail[k]) * KinvK(k, j);
        }
    }
    for (int l = 0; l <= nth; l++) {
        for (int k = 0; k < nt; k++) L0t(k, l) = p.d(l, tail[k]);
        solve_Ut(U, L0t.col(l)); solve_U(U, L0t.col(l));
    }
    const Mat L0 = transpose(L0t); // (the multipliers are -L0'[th;1])
    std::vector<char> active(p.m);
    Mat Lh, Sh;
    Vec lam(nth + 1);
    for (size_t c = 0; c < n_heads; c++) {
        const Ints &h = heads[c];
        const int k = int(h.size());
        Lh = Mat(nth + 1, k); Sh = Mat(k, k);
        for (int j = 0; j < k; j++) {
            std::copy_n(dh.col(h[j]), nth + 1, Lh.col(j));
            for (int i = 0; i < k; i++) Sh(i, j) = S(h[i], h[j]);
        }
        bool ok = solve_posdef(Lh, Sh);
        for (int j = 0; j < k && ok; j++) ok = !is_box_infeasible(Lh.col(j), -Lh(nth, j), nth);
        for (int i = 0; i < nt && ok; i++) {
            std::copy_n(L0.col(i), nth + 1, lam.begin());
            for (int j = 0; j < k; j++) for (int l = 0; l <= nth; l++) lam[l] -= Lh(l, j) * KinvK(i, h[j]);
            ok = !is_box_infeasible(lam.data(), -lam[nth], nth);
        }
        if (!ok) continue;
        std::fill(active.begin(), active.end(), 0);
        for (int i : tail) active[i] = 1;
        for (int j : h) active[hrows[j]] = 1;
        ex.AS.clear(); ex.IS.clear();
        for (int i = 0; i < p.m; i++) (active[i] ? ex.AS : ex.IS).push_back(i);
        if (!ex.test().optimal) continue;
        found.push_back({ex.AS, At ? touching_rows(ex, *At, never_active) : Ints()});
    }
}

// Number of subsets with at most k of n elements
double n_subsets(int n, int k) {
    double sum = 1, prod = 1;
    for (int j = 1; j <= std::min(n, k); j++) sum += prod *= double(n - j + 1) / j;
    return sum;
}

struct Tail { Ints AS; int n; }; // n: number of constraints that have been added to an active set of the previous problem

// All sets that are given by extending the active sets with at most nmax of the constraints in touching
std::vector<Tail> extend_tails(const std::vector<ActiveSet> &ASs, int nmax, std::unordered_map<Ints, int, IntsHash> &ids) {
    std::vector<Tail> tails;
    for (const ActiveSet &as : ASs) {
        std::vector<Ints> exts{{}};
        const int nr = int(as.touching.size());
        for (int n = 0; n <= std::min(nmax, nr); n++) {
            if (n > 0) {
                std::vector<Ints> next;
                for (const Ints &e : exts)
                    for (int i = e.empty() ? 0 : e.back() + 1; i < nr; i++) { next.push_back(e); next.back().push_back(i); }
                exts = std::move(next);
            }
            for (const Ints &e : exts) {
                Ints tail = as.AS;
                for (int i : e) tail.push_back(as.touching[i]);
                std::sort(tail.begin(), tail.end());
                auto it = ids.emplace(tail, int(tails.size()));
                if (it.second) tails.push_back({std::move(tail), n});
                else tails[it.first->second].n = std::min(tails[it.first->second].n, n);
            }
        }
    }
    return tails;
}

// The mirrored active set. Returns false if some constraint does not have a mirrored one
bool mirror_AS(const Ints &AS, const Ints &mirror, Ints &out) {
    out.clear();
    for (int i : AS) { if (mirror[i] < 0) return false; out.push_back(mirror[i]); }
    std::sort(out.begin(), out.end());
    return true;
}

// Find the optimal active sets that are given by tails (from the previous tail problem) + heads, where the heads contain
// constraints in hrows, and Jh are the variables that are added compared with the previous problem
int solve_stage(const Problem &p, const Theta &T, const Mat &A, const std::vector<ActiveSet> &ASs, const Ints &hrows, const Ints &Jh,
                const std::vector<char> &never_active, const pdaqp_options &o, bool is_last, double max_work, const Ints &mirror,
                Clock::time_point t0, std::vector<ActiveSet> &found, StagewiseResult &out) {
    const int nJh = int(Jh.size());
    Mat Ah(int(hrows.size()), nJh);
    for (int j = 0; j < nJh; j++) for (int i = 0; i < Ah.r; i++) Ah(i, j) = A(hrows[i], Jh[j]);
    const std::vector<Ints> heads = head_sets(Ah, nJh);
    std::unordered_map<Ints, int, IntsHash> tail_ids;
    const std::vector<Tail> tails = extend_tails(ASs, nJh, tail_ids);
    Mat At = transpose(A); // (normalized)
    for (int i = 0; i < At.c; i++) {
        const double s = norm2(At.col(i), At.r);
        for (int j = 0; j < At.r; j++) At(j, i) /= s;
    }

    // Only one of two mirrored active sets is needed => also only one of two mirrored heads if the tail is its own mirror
    Ints hmirror(hrows.size(), -1), other;
    for (size_t k = 0; k < hrows.size(); k++) {
        auto it = std::find(hrows.begin(), hrows.end(), mirror[hrows[k]]);
        if (it != hrows.end()) hmirror[k] = int(it - hrows.begin());
    }
    std::vector<Ints> half;
    for (const Ints &h : heads) if (!mirror_AS(h, hmirror, other) || h <= other) half.push_back(h);
    struct Item { const Ints *tail; const std::vector<Ints> *heads; size_t n; };
    std::vector<Item> items;
    double n_explored = 0;
    for (const Tail &t : tails) {
        const bool has_mirror = mirror_AS(t.AS, mirror, other);
        if (has_mirror && !(t.AS <= other) && tail_ids.count(other)) continue;
        const std::vector<Ints> &hs = has_mirror && other == t.AS ? half : heads;
        // LICQ requires that (number of added constraints) + length(head) <= length(Jh)
        const size_t n = std::upper_bound(hs.begin(), hs.end(), nJh - t.n, [](int k, const Ints &h) { return k < int(h.size()); }) - hs.begin();
        items.push_back({&t.AS, &hs, n});
        n_explored += double(n);
    }
    if (n_explored > max_work) return WORK_LIMIT;
    out.n_explored += (long long)n_explored;
    const bool uses_mirror = std::any_of(mirror.begin(), mirror.end(), [](int j) { return j >= 0; });
    const double region_limit = uses_mirror ? std::ceil(o.region_limit / 2) : o.region_limit;

    // The results are stored for each item => the order does not depend on the threads
    std::vector<std::vector<ActiveSet>> item_found(items.size());
    std::vector<std::vector<Region>> item_regions(items.size());
    std::atomic<size_t> next{0};
    std::atomic<long long> n_regions{0}, n_lps{0};
    std::atomic<bool> interrupted{false};
    auto stop = [&] { // reason to stop before all items have been tested
        if (interrupted) return int(PDAQP_INTERRUPTED);
        if (seconds_since(t0) > o.time_limit) return int(PDAQP_TIME_LIMIT);
        if (n_explored + double(n_lps) > max_work) return WORK_LIMIT;
        if (is_last && double(n_regions) > region_limit) return int(PDAQP_REGION_LIMIT);
        return int(PDAQP_SOLVED);
    };
    run_threads(int(std::min(size_t(thread_count(o.num_threads)), std::max<size_t>(items.size(), 1))), [&](int thread) {
        Callback callback(o.callback, o.callback_data);
        Explorer ex(p, T, o);
        ex.store_regions = is_last;
        while (stop() == PDAQP_SOLVED) {
            if (thread == 0 && callback.stop(PDAQP_PHASE_STAGE, n_regions, (long long)(items.size() - std::min<size_t>(next, items.size())))) {
                interrupted = true;
                break;
            }
            const size_t c = next++;
            if (c >= items.size()) break;
            const long long lps0 = ex.n_lps;
            test_heads(item_found[c], ex, *items[c].tail, *items[c].heads, items[c].n, hrows, is_last ? nullptr : &At, never_active);
            item_regions[c].swap(ex.regions);
            ex.regions.clear();
            n_regions += (long long)item_found[c].size();
            n_lps += ex.n_lps - lps0;
        }
    });
    out.n_lps += n_lps;
    found.clear();
    out.regions.clear();
    for (size_t c = 0; c < items.size(); c++) {
        std::move(item_found[c].begin(), item_found[c].end(), std::back_inserter(found));
        if (is_last) std::move(item_regions[c].begin(), item_regions[c].end(), std::back_inserter(out.regions));
    }
    return next > items.size() || items.empty() ? int(PDAQP_SOLVED) : stop();
}

// Add the mirrored regions, where at most one region from each mirrored pair is in regions
void add_mirrored_regions(std::vector<Region> &regions, const Ints &mirror, const Problem &p) {
    const size_t n = regions.size();
    const int nth = p.nth;
    Ints AS;
    for (size_t i = 0; i < n; i++) {
        if (!mirror_AS(regions[i].AS, mirror, AS) || AS == regions[i].AS) continue;
        Region cr = regions[i];
        for (double &x : cr.A.v) x = -x;
        for (double &x : cr.th) x = -x;
        for (int k = 0; k < cr.z.c; k++) cr.z(nth, k) = 2 * p.HinvF(nth, k) - cr.z(nth, k);
        for (int k = 0; k < cr.lam.c; k++) {
            const int id = cr.AS[k], id_new = mirror[id];
            double *lam = cr.lam.col(int(std::lower_bound(AS.begin(), AS.end(), id_new) - AS.begin()));
            const double s = p.norm_factors[id] / p.norm_factors[id_new]; // (the constraints are not normalized here)
            for (int l = 0; l <= nth; l++) lam[l] = (l < nth ? -s : s) * regions[i].lam(l, k);
        }
        cr.AS = AS;
        regions.push_back(std::move(cr));
    }
}
} // namespace

// In MPC, variables of earlier stages are part of more constraints. The variables are, hence, sorted by the number of
// (general) constraints that they are part of, where variables that are part of the same constraints have the same stage.
bool detect_stages(const Mat &A, Ints &stage_ids) {
    const int m = A.r, n = A.c;
    std::vector<char> nz(size_t(m) * n);
    Ints row_count(m, 0), general, counts(n, 0), counts_all(n, 0), order(n), var_stages(n);
    for (int i = 0; i < m; i++) {
        double tol = 0;
        for (int j = 0; j < n; j++) tol = std::max(tol, 1e-10 * std::fabs(A(i, j)));
        for (int j = 0; j < n; j++) row_count[i] += nz[size_t(j) * m + i] = std::fabs(A(i, j)) > tol;
        if (row_count[i] > 1) general.push_back(i);
    }
    for (int j = 0; j < n; j++) {
        for (int i = 0; i < m; i++) counts_all[j] += nz[size_t(j) * m + i];
        for (int i : general) counts[j] += nz[size_t(j) * m + i];
    }
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return std::make_pair(counts[a], counts_all[a]) > std::make_pair(counts[b], counts_all[b]);
    });
    int stage = 0, prev = -1;
    for (int j : order) {
        bool same = prev >= 0 && counts[j] > 0 && counts[j] == counts[prev] && counts_all[j] == counts_all[prev];
        for (size_t k = 0; k < general.size() && same; k++)
            same = nz[size_t(j) * m + general[k]] == nz[size_t(prev) * m + general[k]];
        if (!same) stage++;
        var_stages[j] = stage;
        prev = j;
    }
    stage_ids.assign(m, 0);
    for (int j = 0; j < n; j++) for (int i = 0; i < m; i++) if (nz[size_t(j) * m + i]) stage_ids[i] = std::max(stage_ids[i], var_stages[j]);
    size_t n_nested = 0;
    for (int i : general)
        n_nested += row_count[i] == std::count_if(var_stages.begin(), var_stages.end(), [&](int s) { return s <= stage_ids[i]; });
    return !general.empty() && 2 * n_nested >= general.size();
}

bool stagewise(const QP &qp0, const Theta &T0, const Problem &p, const Theta &T, const Ints &stage_ids, const pdaqp_options &o,
               Ints mirror, Clock::time_point t0, double max_work, StagewiseResult &out) {
    const int m = qp0.m(), n = qp0.n(), nth = qp0.nth();
    if (m == 0) return false;
    // The parameters are in [-1,1], and the variables and the constraints are scaled, since the tolerances below otherwise
    // depend on the units. (Only active sets are given by the tail problems => nothing has to be scaled back)
    QP qp = qp0;
    Vec sx(n), sr(m, 0.0);
    for (int j = 0; j < n; j++) sx[j] = qp0.H(j, j) > 0 ? 1 / std::sqrt(qp0.H(j, j)) : 1;
    for (int j = 0; j < n; j++) {
        qp.f[j] *= sx[j];
        for (int i = 0; i < n; i++) qp.H(i, j) = sx[i] * sx[j] * (qp0.H(i, j) + qp0.H(j, i)) / 2;
        for (int i = 0; i < m; i++) { qp.A(i, j) *= sx[j]; sr[i] = std::hypot(sr[i], qp.A(i, j)); }
    }
    for (double &s : sr) s = s > 0 ? 1 / s : 1;
    for (int j = 0; j < n; j++) for (int i = 0; i < m; i++) qp.A(i, j) *= sr[i];
    for (int i = 0; i < m; i++) qp.b[i] *= sr[i];
    for (int l = 0; l < nth; l++) {
        const double center = (T0.lb[l] + T0.ub[l]) / 2, width = (T0.ub[l] - T0.lb[l]) / 2;
        for (int j = 0; j < n; j++) { qp.f[j] += sx[j] * qp0.F(j, l) * center; qp.F(j, l) *= sx[j] * width; }
        for (int i = 0; i < m; i++) { qp.b[i] += sr[i] * qp0.B(i, l) * center; qp.B(i, l) *= sr[i] * width; }
    }
    Ints var_stages, con_stages, all(m);
    std::iota(all.begin(), all.end(), 0);
    get_stages(qp.A, stage_ids, var_stages, con_stages);
    const int N = *std::max_element(var_stages.begin(), var_stages.end());
    if (N == 1 || std::count(con_stages.begin(), con_stages.end(), 0) > 0) return false;
    // The number of heads explodes if a stage has too many variables and constraints
    for (int k = 1; k <= N; k++)
        if (n_subsets(int(std::count(con_stages.begin(), con_stages.end(), k)),
                      int(std::count(var_stages.begin(), var_stages.end(), k))) > 1e5) return false;
    LiftedLP lp(qp, T);
    bound_slacks(lp);

    // Constraints that are inactive for all feasible (th,z) cannot be part of an optimal active set
    std::vector<char> never_active(m);
    for (int i = 0; i < m; i++) {
        Vec c(nth + n);
        for (int j = 0; j < n; j++) c[nth + j] = -qp.A(i, j);
        const double s = norm2(&c[nth], n);
        for (int l = 0; l < nth; l++) c[l] = qp.B(i, l);
        for (double &x : c) x /= s;
        never_active[i] = lp(c, all) + qp.b[i] / s > 1e-5;
    }
    // Only use the symmetry if it respects the stages
    bool use_mirror = !mirror.empty() && o.use_symmetry;
    for (int i = 0; i < m && use_mirror; i++) use_mirror = mirror[i] < 0 || con_stages[mirror[i]] == con_stages[i];
    if (!use_mirror) mirror.assign(m, -1);
    const std::vector<char> never = never_active;
    for (int i = 0; i < m; i++) if (mirror[i] >= 0 && never[mirror[i]]) never_active[i] = 1;

    // Only the active sets are needed from the tails. Moreover, low-dimensional regions should be kept. Such regions can be
    // bounded by almost parallel halfplanes, which requires a low sing_tol. A primal_tol that is too high results in many
    // empty regions being kept, while one that is too low might discard low-dimensional ones.
    pdaqp_options o_tail = o;
    o_tail.lowdim_tol = 0;
    std::vector<const char *> names{"sing_tol", "primal_tol"};
    Vec values{1e-18, 1e-7};
    names.insert(names.begin(), o.daqp_setting_names, o.daqp_setting_names + o.n_daqp_settings);
    values.insert(values.begin(), o.daqp_setting_values, o.daqp_setting_values + o.n_daqp_settings);
    o_tail.n_daqp_settings = int(names.size());
    o_tail.daqp_setting_names = names.data(); o_tail.daqp_setting_values = values.data();

    std::vector<ActiveSet> ASs{{}}; // (indices in the full problem)
    for (int k = N; k >= 1; k--) {
        Ints rows, J, P, Jh, hrows, pos(m, -1);
        for (int i = 0; i < m; i++) if (con_stages[i] >= k) { pos[i] = int(rows.size()); rows.push_back(i); }
        for (int j = 0; j < n; j++) {
            if (var_stages[j] == k) Jh.push_back(int(J.size()));
            (var_stages[j] >= k ? J : P).push_back(j);
        }
        for (int i = 0; i < m; i++) if (con_stages[i] == k && !never_active[i]) hrows.push_back(pos[i]);
        QP tail;
        Problem p_tail;
        Theta T_tail, Tn_tail;
        if (k > 1) {
            if (!tail_problem(lp, J, P, rows, tail, T_tail)) return false;
            Vec center, width;
            if (setup_problem(tail, T_tail, p_tail, center, width) != PDAQP_SOLVED || p_tail.kind != Kind::LDP) return false;
            if (!normalize_theta(T_tail, center, width, Tn_tail)) return false;
        }
        // (the number of extensions can explode if many constraints are degenerate)
        const double work_left = max_work - double(out.n_explored) - double(out.n_lps);
        double n_extended = 0;
        for (const ActiveSet &as : ASs) n_extended += n_subsets(int(as.touching.size()), int(Jh.size()));
        out.status = WORK_LIMIT;
        if (n_extended <= work_left) {
            for (ActiveSet &as : ASs) { for (int &i : as.AS) i = pos[i]; for (int &i : as.touching) i = pos[i]; }
            std::vector<char> never_k;
            Ints mirror_k;
            for (int i : rows) { never_k.push_back(never_active[i]); mirror_k.push_back(mirror[i] >= 0 ? pos[mirror[i]] : -1); }
            std::vector<ActiveSet> found;
            out.status = solve_stage(k > 1 ? p_tail : p, k > 1 ? Tn_tail : T, k > 1 ? tail.A : qp.A, ASs, hrows, Jh, never_k,
                                     k > 1 ? o_tail : o, k == 1, work_left, mirror_k, t0, found, out);
            ASs = std::move(found);
            for (ActiveSet &as : ASs) { for (int &i : as.AS) i = rows[i]; for (int &i : as.touching) i = rows[i]; }
        }
        if (out.status != PDAQP_SOLVED) break;
    }
    add_mirrored_regions(out.regions, mirror, p);
    return true;
}
} // namespace pdaqp
