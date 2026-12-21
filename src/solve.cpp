// Explicit solution of mpQPs through combinatorial adjacency (port of mpsolve in ParametricDAQP.jl)
#include "internal.hpp"

namespace pdaqp {
namespace {

// ---------------------------------------------- Active sets ----------------------------------------------
// Active sets are bitsets of W words
template <int W> struct Bits {
    uint64_t w[W];
    bool operator==(const Bits &o) const {
        for (int i = 0; i < W; i++) if (w[i] != o.w[i]) return false;
        return true;
    }
    bool test(int i) const { return (w[i >> 6] >> (i & 63)) & 1; }
    void set(int i) { w[i >> 6] |= uint64_t(1) << (i & 63); }
    void clear(int i) { w[i >> 6] &= ~(uint64_t(1) << (i & 63)); }
    bool intersects(const Bits &o) const {
        uint64_t s = 0;
        for (int i = 0; i < W; i++) s |= w[i] & o.w[i];
        return s != 0;
    }
    uint64_t hash() const {
        uint64_t h = 0x9E3779B97F4A7C15ull;
        for (int i = 0; i < W; i++) {
            h = (h ^ w[i]) * 0xBF58476D1CE4E5B9ull;
            h ^= h >> 32;
        }
        h *= 0x94D049BB133111EBull;
        return h ^ (h >> 31);
    }
};

// Hash set with linear probing. Empty slots contain the empty active set, which is handled separately
template <int W> class ActiveSets {
    std::vector<Bits<W>> slots;
    size_t n = 0, mask;
    bool has_empty = false;
    static bool is_empty(const Bits<W> &b) { return b == Bits<W>{}; }
    void grow() {
        std::vector<Bits<W>> old(slots.size() * 2);
        old.swap(slots);
        mask = slots.size() - 1;
        for (const auto &b : old) {
            if (is_empty(b)) continue;
            size_t i = b.hash() & mask;
            while (!is_empty(slots[i])) i = (i + 1) & mask;
            slots[i] = b;
        }
    }
public:
    ActiveSets() : slots(1024), mask(1023) {}
    size_t size() const { return n + has_empty; }
    // Returns false if b is already in the set
    bool insert(const Bits<W> &b) {
        if (is_empty(b)) return has_empty ? false : (has_empty = true);
        size_t i = b.hash() & mask;
        for (; !is_empty(slots[i]); i = (i + 1) & mask)
            if (slots[i] == b) return false;
        slots[i] = b;
        if (++n * 10 > slots.size() * 6) grow();
        return true;
    }
};

// ----------------------------------------------- Setup ----------------------------------------------------
// Limits of the outputs that are given by single constraints that do not depend on the parameters
Mat output_limits(const QP &q) {
    Mat lims(int(q.out.size()), 2);
    for (int k = 0; k < lims.r; k++) {
        lims(k, 0) = -1e30; lims(k, 1) = 1e30;
        for (int i = 0; i < q.m(); i++) {
            const double a = q.A(i, q.out[k]);
            if (a != 1 && a != -1) continue;
            int nnz = 0;
            for (int j = 0; j < q.n(); j++) nnz += q.A(i, j) != 0;
            for (int j = 0; j < q.nth(); j++) nnz += q.B(i, j) != 0;
            if (nnz != 1) continue;
            if (a == 1) lims(k, 1) = std::min(q.b[i], lims(k, 1));
            else lims(k, 0) = std::max(-q.b[i], lims(k, 0));
        }
    }
    return lims;
}

// The problem without fixed parameters, and with constraints that are one-sided. ids are the original constraints
// (empty if these have not been changed)
pdaqp_status load_problem(const pdaqp_problem &p, const pdaqp_theta &t, const pdaqp_options &o, QP &q, Theta &T,
                          std::vector<int> &ids, std::vector<int> &stage_ids, ParameterMap &params) {
    const int n = p.n, m = p.m, ms = p.ms;
    if (n <= 0 || m < 0 || p.nth <= 0 || t.nc < 0 || p.n_out < 0 || ms < 0 || ms > std::min(m, n) || !p.H || !p.F ||
        !t.lb || !t.ub || (m > ms && !p.A) || (m > 0 && !p.b) || (t.nc > 0 && (!t.A || !t.b)) ||
        (p.n_out > 0 && !p.out_inds) || o.chunk_size <= 0)
        return PDAQP_INVALID_INPUT;
    auto is_finite = [](const double *x, size_t len) { return !x || std::all_of(x, x + len, [](double v) { return std::isfinite(v); }); };
    auto is_bound = [](const double *x, int len, double s) { // (infinite bounds are allowed)
        return !x || std::all_of(x, x + len, [&](double v) { return s * v > -INFINITY; });
    };
    if (!is_finite(p.H, size_t(n) * n) || !is_finite(p.f, n) || !is_finite(p.F, size_t(n) * p.nth) ||
        !is_finite(p.A, size_t(m - ms) * n) || !is_finite(p.B, size_t(m) * p.nth) || !is_finite(t.lb, p.nth) ||
        !is_finite(t.ub, p.nth) || !is_finite(t.A, size_t(t.nc) * p.nth) || !is_bound(p.b, m, 1) || !is_bound(p.bl, m, -1) ||
        !is_bound(t.b, t.nc, 1))
        return PDAQP_INVALID_INPUT;
    for (int i = 0; i < p.n_out; i++) if (p.out_inds[i] < 0 || p.out_inds[i] >= n) return PDAQP_INVALID_INPUT;
    for (int i = 0; p.bounds_table && i < m; i++)
        if (p.bounds_table[i] < 0 || p.bounds_table[i] >= m) return PDAQP_INVALID_INPUT;

    // Parameters with lb = ub are eliminated
    std::vector<int> free_ids, fix_ids;
    for (int i = 0; i < p.nth; i++) {
        const double w = t.ub[i] - t.lb[i];
        if (w < -o.eps_zero) return PDAQP_EMPTY_PARAMETER_REGION;
        (w < o.eps_zero ? fix_ids : free_ids).push_back(i);
    }
    const int nth = int(free_ids.size());
    if (nth == 0) return PDAQP_INVALID_INPUT;
    params.set(p.nth, fix_ids.empty() ? nullptr : free_ids.data(), t.ub, nth);
    auto reduce = [&](const double *X, const double *x0, int r, Mat &Y, Vec &y) {
        Y = Mat(r, nth); y.assign(r, 0.0);
        if (x0) std::copy_n(x0, r, y.begin());
        if (!X) return;
        for (int k = 0; k < nth; k++) std::copy_n(X + size_t(free_ids[k]) * r, r, Y.col(k));
        for (int id : fix_ids) for (int i = 0; i < r; i++) y[i] += X[size_t(id) * r + i] * t.ub[id];
    };
    q.H = Mat(n, n);
    std::copy_n(p.H, size_t(n) * n, q.H.v.begin());
    reduce(p.F, p.f, n, q.F, q.f);
    Vec shift; // from the fixed parameters
    reduce(p.B, nullptr, m, q.B, shift);
    for (int i = 0; i < m; i++) q.b.push_back(std::min(p.b[i], 1e30) + shift[i]);
    q.A = Mat(m, n);
    for (int j = 0; j < n; j++) {
        if (j < ms) q.A(j, j) = 1;
        for (int i = ms; i < m; i++) q.A(i, j) = p.A[size_t(j) * (m - ms) + i - ms];
    }
    if (p.n_out > 0) q.out.assign(p.out_inds, p.out_inds + p.n_out);
    else for (int i = 0; i < n; i++) q.out.push_back(i);
    q.is_equality.assign(m, 0);
    for (int i = 0; p.is_equality && i < m; i++) q.is_equality[i] = p.is_equality[i] != 0;
    for (int i = 0; i < m; i++) q.bounds_table.push_back(p.bounds_table ? p.bounds_table[i] : i);
    if (p.stage_ids) stage_ids.assign(p.stage_ids, p.stage_ids + m);

    T.A.r = nth;
    Vec a(nth);
    for (int k : free_ids) { T.lb.push_back(t.lb[k]); T.ub.push_back(t.ub[k]); }
    for (int i = 0; i < t.nc; i++) {
        const double *ai = t.A + size_t(i) * p.nth;
        double b = std::min(t.b[i], 1e30);
        for (int id : fix_ids) b -= ai[id] * t.ub[id];
        for (int k = 0; k < nth; k++) a[k] = ai[free_ids[k]];
        T.A.append_col(a.data()); T.b.push_back(b);
    }
    if (!p.bl && ms == 0 && !p.is_soft) return PDAQP_SOLVED;

    // One-sided constraints
    QP s;
    s.H = q.H; s.F = q.F; s.f = q.f; s.out = q.out;
    std::vector<char> soft;
    std::vector<int> stages;
    Mat At(n, 0), Bt(nth, 0);
    for (int side = 0; side < (p.bl ? 2 : 1); side++)
        for (int i = 0; i < m; i++) {
            const bool is_eq = q.is_equality[i] || (p.bl && std::fabs(p.b[i] - p.bl[i]) < 1e-12);
            const double sgn = side == 0 ? 1 : -1, b0 = side == 0 ? p.b[i] : -p.bl[i];
            if (side == 1 && is_eq) continue;
            if (b0 >= 1e20) continue; // no bound
            Vec row(n), brow(nth);
            for (int j = 0; j < n; j++) row[j] = sgn * q.A(i, j);
            for (int k = 0; k < nth; k++) brow[k] = sgn * q.B(i, k);
            At.append_col(row.data()); Bt.append_col(brow.data());
            s.b.push_back(b0 + sgn * shift[i]);
            s.is_equality.push_back(is_eq);
            soft.push_back(p.is_soft && p.is_soft[i] && !is_eq);
            ids.push_back(i + side * m);
            if (p.stage_ids) stages.push_back(p.stage_ids[i]);
        }
    const int mt = At.c;
    std::vector<int> pos(2 * size_t(m), -1);
    for (int k = 0; k < mt; k++) pos[ids[k]] = k;
    for (int k = 0; k < mt; k++) {
        const int i = ids[k], other = p.bl ? pos[(i + m) % (2 * m)] : pos[q.bounds_table[i]];
        s.bounds_table.push_back(other >= 0 ? other : k);
    }
    // Slack variables, where the slacks are scaled by the norms of the constraints in the metric given by H
    std::vector<int> slack(m, -1);
    int ns = 0;
    for (int k = 0; k < mt; k++) if (soft[k] && slack[ids[k] % m] < 0) slack[ids[k] % m] = o.single_soft ? 0 : ns++;
    if (ns == 0 && std::count(soft.begin(), soft.end(), 1) > 0) ns = 1;
    s.A = transpose(At); s.B = transpose(Bt);
    if (ns > 0) {
        Mat R(n, n);
        for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) R(i, j) = (q.H(i, j) + q.H(j, i)) / 2;
        if (!cholesky_nonsingular(R.v.data(), n)) return PDAQP_UNSUPPORTED;
        Mat H(n + ns, n + ns), F(n + ns, nth);
        for (int j = 0; j < n; j++) std::copy_n(q.H.col(j), n, H.col(j));
        for (int j = n; j < n + ns; j++) H(j, j) = o.soft_weight;
        for (int k = 0; k < nth; k++) std::copy_n(q.F.col(k), n, F.col(k));
        s.H = H; s.F = F;
        s.f.resize(n + ns, 0.0);
        s.A.c += ns; s.A.v.resize(size_t(mt) * (n + ns), 0.0);
        for (int k = 0; k < mt; k++) {
            if (!soft[k]) continue;
            solve_Ut(R, At.col(k));
            s.A(k, n + slack[ids[k] % m]) = -norm2(At.col(k), n);
        }
    }
    q = std::move(s);
    stage_ids = std::move(stages);
    return PDAQP_SOLVED;
}

// ---------------------------------------------- Symmetry --------------------------------------------------
// Is g_i'y <= c_i inactive for all feasible y = (th,x)?
bool is_never_active(const Mat &G, const Vec &c, const std::vector<char> &is_eq, int i, int nth) {
    Mat A = G;
    Vec b = c, g(G.r), obj(G.r), y;
    for (int j = 0; j < G.c; j++) {
        if (!is_eq[j]) continue;
        for (int l = 0; l < G.r; l++) g[l] = -G(l, j);
        A.append_col(g.data()); b.push_back(-c[j]);
    }
    for (int sgn : {1, -1})
        for (int l = 0; l < nth; l++) {
            std::fill(g.begin(), g.end(), 0.0);
            g[l] = sgn;
            A.append_col(g.data()); b.push_back(1.0);
        }
    for (int l = 0; l < G.r; l++) obj[l] = -G(l, i);
    return solve_lp(obj, A, b, y) == DAQP_EXIT_OPTIMAL && dot(G.col(i), y.data(), G.r) < c[i] - 1e-6;
}
// Does the solution only change sign when the parameter does? (relative to the center and the unconstrained solution
// there): each constraint must have a mirrored constraint, or never be active. mirror[i] is the mirrored constraint (-1 if
// there is none, or if it is already the mirror of a copy of the constraint, which then gives the same regions)
bool mirrored_constraints(const Problem &p, const Theta &T, std::vector<int> &mirror) {
    if (p.kind == Kind::QP) return false; // (the solution might not be unique)
    const double tol = 1e-9;
    const int nth = p.nth, ny = nth + p.n, N = p.m + T.A.c;
    Mat G(ny, N); // constraints on (th,x), where x is relative to the unconstrained solution in the center
    Vec c(N);
    std::vector<char> is_eq(N, 0);
    for (int i = 0; i < N; i++) {
        double *g = G.col(i);
        if (i < p.m) {
            std::copy_n(p.G.col(i), ny, g);
            c[i] = p.d(nth, i) * p.norm_factors[i];
            is_eq[i] = p.is_equality[i];
        } else {
            std::copy_n(T.A.col(i - p.m), nth, g);
            c[i] = T.b[i - p.m];
        }
        const double s = std::max(norm2(g, ny), 1e-12);
        for (int l = 0; l < ny; l++) g[l] /= s;
        c[i] /= s;
    }
    // Is constraint j constraint i with g multiplied by sg, and c by sc?
    auto same = [&](int i, int j, double sg, double sc) {
        if (is_eq[i] != is_eq[j] || !(std::fabs(c[j] - sc * c[i]) <= tol * std::max(1.0, std::fabs(c[i])))) return false;
        for (int l = 0; l < ny; l++) if (!(std::fabs(G(l, j) - sg * G(l, i)) <= tol)) return false;
        return true;
    };
    mirror.assign(N, -1);
    for (int i = 0; i < N; i++) {
        if (mirror[i] >= 0) continue;
        int j = 0;
        while (j < N && !(mirror[j] < 0 && same(i, j, -1, 1))) j++;
        if (j < N) { mirror[i] = j; mirror[j] = i; continue; }
        for (j = 0; j < N; j++) if (same(i, j, -1, 1) || (is_eq[i] && same(i, j, 1, -1))) break;
        if (j < N) continue;
        if (is_eq[i] || !is_never_active(G, c, is_eq, i, nth)) return false;
    }
    mirror.resize(p.m);
    for (int &j : mirror) if (j >= p.m) j = -1;
    return true;
}

// ------------------------------------------- Initial active set -------------------------------------------
pdaqp_status initial_active_set(const Problem &p, const Theta &T, std::vector<char> &AS) {
    const int nth = p.nth, n = p.n, nc = T.A.c;
    std::vector<int> sense(p.m, 0);
    for (int i = 0; i < p.m; i++) if (p.is_equality[i]) sense[i] = DAQP_ACTIVE + DAQP_IMMUTABLE;
    auto solve_at = [&](const Vec &th) { // th has a 1 as last element
        Vec bu(p.m), f;
        for (int i = 0; i < p.m; i++) bu[i] = dot(p.d.col(i), th.data(), nth + 1);
        Model::Extra extra;
        if (p.kind != Kind::LDP) {
            extra.H = &p.H;
            f.assign(n, 0.0);
        }
        if (p.kind == Kind::VI) extra.is_avi = true;
        if (p.kind == Kind::QP) {
            extra.eps_prox = 1e-6; // since the Hessian is singular
            for (int j = 0; j < n; j++) f[j] = dot(p.F.col(j), th.data(), nth + 1);
        }
        Model model(p.Mt, bu, f, sense, extra);
        const int exitflag = model.solve();
        for (int i = 0; i < p.m; i++) AS[i] = p.is_equality[i] || (exitflag > 0 && std::fabs(model.lam[i]) > 0);
        return exitflag;
    };
    Vec th(nth + 1, 0.0);
    th[nth] = 1;
    AS.assign(p.m, 0);
    if (std::all_of(T.b.begin(), T.b.end(), [](double b) { return b >= 0; }) && solve_at(th) == DAQP_EXIT_OPTIMAL)
        return PDAQP_SOLVED;

    // Solve a lifted feasibility problem in (th,x)-space to find an initial point (with bounds on th)
    const int mt = p.m + nc + 2 * nth;
    sense.resize(mt, 0);
    Mat At(nth + n, mt);
    Vec bu(mt, 1.0);
    for (int l = 0; l < nth; l++) { At(l, p.m + nc + 2 * l) = 1; At(l, p.m + nc + 2 * l + 1) = -1; }
    std::copy(p.G.v.begin(), p.G.v.end(), At.v.begin());
    std::copy(p.g.begin(), p.g.end(), bu.begin());
    for (int i = 0; i < nc; i++) { std::copy_n(T.A.col(i), nth, At.col(p.m + i)); bu[p.m + i] = T.b[i]; }
    Model lifted(At, bu, {}, sense);
    if (lifted.solve() != DAQP_EXIT_OPTIMAL) return PDAQP_NO_FEASIBLE_PARAMETER;
    std::copy_n(lifted.x.data(), nth, th.data());
    sense.resize(p.m);
    return solve_at(th) == DAQP_EXIT_UNBOUNDED ? PDAQP_UNBOUNDED : PDAQP_SOLVED;
}

// ---------------------------------------------- Exploration -----------------------------------------------
// Pairs of constraints that cannot be active at the same time
template <int W>
std::vector<Bits<W>> get_ignore_masks(const Problem &p, const Theta &T, const std::vector<int> &cands, long long &n_lps) {
    const int nth = p.nth;
    std::vector<Bits<W>> masks(p.m, Bits<W>{});
    Mat At(nth + p.n, p.m + T.A.c);
    Vec bu(p.m + T.A.c);
    std::vector<int> sense(p.m + T.A.c, 0);
    std::copy(p.G.v.begin(), p.G.v.end(), At.v.begin());
    std::copy(p.g.begin(), p.g.end(), bu.begin());
    for (int i = 0; i < p.m; i++) if (p.is_equality[i]) sense[i] = DAQP_ACTIVE + DAQP_IMMUTABLE;
    for (int i = 0; i < T.A.c; i++) { std::copy_n(T.A.col(i), nth, At.col(p.m + i)); bu[p.m + i] = T.b[i]; }
    Model lifted(At, bu, {}, sense);
    for (int j : cands)
        for (int i : cands) {
            bool ignore = i == j || p.bounds_table[i] == j;
            if (!ignore) {
                if (j > i) continue;
                lifted.sense[i] = lifted.sense[j] = DAQP_ACTIVE + DAQP_IMMUTABLE;
                lifted.update_sense();
                ignore = lifted.solve() == DAQP_EXIT_INFEASIBLE;
                n_lps++;
                lifted.sense[i] = lifted.sense[j] = 0;
            }
            if (ignore) { masks[i].set(j); masks[j].set(i); }
        }
    return masks;
}

// Solves the problem stage by stage, given a limit on the work. Returns false if this is not possible
using StagewiseSolver = std::function<bool(double, StagewiseResult &)>;

void store(StagewiseResult &r, Clock::time_point t0, pdaqp_solution &sol) {
    sol.regions = std::move(r.regions);
    sol.info.status = pdaqp_status(r.status);
    sol.info.n_lps += r.n_lps;
    sol.info.n_explored += r.n_explored;
    sol.info.used_stages = 1;
    sol.info.solve_time = seconds_since(t0);
}

template <int W>
void explore(const Problem &p, Theta T, const std::vector<char> &AS0, const pdaqp_options &o, StagewiseSolver stagewise,
             Clock::time_point t0, pdaqp_solution &sol) {
    // Zero rows are seen as parameter constraints, and equality constraints are always active
    std::vector<int> cands;
    Vec a(p.nth);
    for (int i = 0; i < p.m; i++) {
        if (p.norm_factors[i] <= o.eps_zero) {
            for (int l = 0; l < p.nth; l++) a[l] = -p.d(l, i);
            T.A.append_col(a.data());
            T.b.push_back(p.d(p.nth, i));
        } else if (!p.is_equality[i]) cands.push_back(i);
    }
    Explorer ex(p, T, o);
    const auto masks = get_ignore_masks<W>(p, T, cands, ex.n_lps);
    using AS = Bits<W>;
    ActiveSets<W> explored;
    size_t stagewise_after = 10000;
    Callback callback(o.callback, o.callback_data);
    bool interrupted = false;
    std::vector<AS> S, Sup, Sdown;
    AS as0{};
    for (int i = 0; i < p.m; i++) if (AS0[i]) as0.set(i);
    S.push_back(as0);
    explored.insert(as0);
    sol.info.status = PDAQP_SOLVED;
    while (!S.empty() || !Sdown.empty() || !Sup.empty()) {
        if (interrupted) { sol.info.status = PDAQP_INTERRUPTED; break; }
        if (seconds_since(t0) > o.time_limit) { sol.info.status = PDAQP_TIME_LIMIT; break; }
        if (double(ex.regions.size()) > o.region_limit) { sol.info.status = PDAQP_REGION_LIMIT; break; }
        // Switch to stage-wise exploration. If it requires too much work: continue as usual, and try again later
        if (stagewise && explored.size() >= stagewise_after) {
            StagewiseResult r;
            if (!stagewise(100.0 * double(explored.size()), r)) stagewise = nullptr;
            else if (r.status == PDAQP_SOLVED) {
                sol.info.n_lps = ex.n_lps;
                sol.info.n_explored = (long long)explored.size();
                store(r, t0, sol);
                return;
            } else if (r.status == PDAQP_INTERRUPTED) { interrupted = true; continue; }
            else stagewise_after = 10 * explored.size();
        }
        while (S.size() < size_t(o.chunk_size) && !Sdown.empty()) { // First try to add constraints ...
            const AS as = Sdown.back(); Sdown.pop_back();
            for (int i : cands) {
                if (as.intersects(masks[i])) continue;
                AS next = as; next.set(i);
                if (explored.insert(next)) S.push_back(next);
            }
        }
        while (S.size() < size_t(o.chunk_size) && !Sup.empty()) { // ... and then to remove constraints
            const AS as = Sup.back(); Sup.pop_back();
            for (int i : cands) {
                if (!as.test(i)) continue;
                AS next = as; next.clear(i);
                if (explored.insert(next)) S.push_back(next);
            }
        }
        while (!S.empty() && !interrupted) {
            interrupted = callback.stop(PDAQP_PHASE_SOLVE, (long long)ex.regions.size(), (long long)(S.size() + Sup.size() + Sdown.size()));
            const AS as = S.back(); S.pop_back();
            ex.AS.clear(); ex.IS.clear();
            for (int i = 0; i < p.m; i++) (as.test(i) ? ex.AS : ex.IS).push_back(i);
            const auto next = ex.test();
            if (next.up) Sup.push_back(as);
            if (next.down) Sdown.push_back(as);
        }
    }
    sol.regions = std::move(ex.regions);
    sol.info.n_lps = ex.n_lps;
    sol.info.n_explored = (long long)explored.size();
    sol.info.solve_time = seconds_since(t0);
}
} // namespace

// Scale the variables in G'[th;x] <= g to make the elements of similar size (Ruiz equilibration)
static void equilibrate_variables(Mat &G, int nth) {
    Vec sx(G.r, 1.0), sr(G.c, 1.0), x(G.r), r(G.c);
    for (int iter = 0; iter < 10; iter++) {
        std::fill(x.begin(), x.end(), 0.0); std::fill(r.begin(), r.end(), 0.0);
        for (int i = 0; i < G.c; i++)
            for (int l = 0; l < G.r; l++) {
                const double a = sx[l] * sr[i] * std::fabs(G(l, i));
                x[l] = std::max(x[l], a); r[i] = std::max(r[i], a);
            }
        for (int l = nth; l < G.r; l++) if (x[l] > 0) sx[l] /= std::sqrt(x[l]);
        for (int i = 0; i < G.c; i++) if (r[i] > 0) sr[i] /= std::sqrt(r[i]);
    }
    for (int i = 0; i < G.c; i++) for (int l = nth; l < G.r; l++) G(l, i) *= sx[l];
}

pdaqp_status setup_problem(const QP &q, const Theta &T, Problem &p, Vec &center, Vec &width) {
    const int n = p.n = q.n(), m = p.m = q.m(), nth = p.nth = q.nth();
    // F and B with parameters that are scaled to [-1,1] (the last column is the constant term)
    center.resize(nth); width.resize(nth);
    for (int k = 0; k < nth; k++) { center[k] = (T.lb[k] + T.ub[k]) / 2; width[k] = (T.ub[k] - T.lb[k]) / 2; }
    auto normalized = [&](const Mat &X, const Vec &x) {
        Mat Y = X;
        Y.append_col(x.data());
        for (int k = 0; k < nth; k++)
            for (int i = 0; i < Y.r; i++) { Y(i, nth) += X(i, k) * center[k]; Y(i, k) *= width[k]; }
        return Y;
    };
    Mat V = normalized(q.F, q.f);
    const Mat B = normalized(q.B, q.b);
    p.Mt = transpose(q.A);
    p.d = transpose(B);
    p.G = Mat(nth + n, m); p.g = q.b;
    for (int i = 0; i < m; i++) {
        for (int l = 0; l < nth; l++) p.G(l, i) = -p.d(l, i);
        std::copy_n(p.Mt.col(i), n, p.G.col(i) + nth);
        p.g[i] = p.d(nth, i);
    }
    equilibrate_variables(p.G, nth);
    p.norm_factors.assign(m, 1.0);
    p.is_equality = q.is_equality; p.bounds_table = q.bounds_table; p.out = q.out;
    p.out_lims = output_limits(q);
    const int nz = int(p.out.size());
    p.HinvAt = Mat(nz, m); p.HinvF = Mat(nth + 1, nz);

    double diff = 0, nrm = 0;
    Mat R(n, n);
    for (int j = 0; j < n; j++)
        for (int i = 0; i < n; i++) {
            const double hij = q.H(i, j), hji = q.H(j, i);
            R(i, j) = (hij + hji) / 2;
            diff += (hij - hji) * (hij - hji); nrm += hij * hij;
        }
    if (std::sqrt(diff) > 1e-9 * std::sqrt(nrm)) {
        p.kind = Kind::VI;
        p.H = q.H;
        Mat H = q.H, H2 = q.H, HinvAt = p.Mt;
        if (solve_lu(H, V) == 0 || solve_lu(H2, HinvAt) == 0) return PDAQP_UNSUPPORTED;
        p.K = multiply(transpose(HinvAt), p.Mt);
        for (int i = 0; i < m; i++) {
            for (int l = 0; l <= nth; l++) p.d(l, i) += dot(p.Mt.col(i), V.col(l), n);
            for (int k = 0; k < nz; k++) p.HinvAt(k, i) = HinvAt(p.out[k], i);
        }
        for (int l = 0; l <= nth; l++) for (int k = 0; k < nz; k++) p.HinvF(l, k) = -V(p.out[k], l);
        return PDAQP_SOLVED;
    }
    const Mat Hsym = R;
    if (!cholesky_nonsingular(R.v.data(), n)) {
        // Is H positive semidefinite?
        Mat S = Hsym;
        for (int j = 0; j < n; j++) S(j, j) += 1e-9 * std::max(1.0, std::sqrt(nrm));
        if (!cholesky(S.v.data(), n)) return PDAQP_UNSUPPORTED;
        p.kind = Kind::QP;
        p.H = Hsym;
        p.F = transpose(V);
        p.rank_deficiency = n - matrix_rank(Hsym);
        return PDAQP_SOLVED;
    }
    p.kind = Kind::LDP; // H = R'R => M' = R'\A', V = R'\F, d = (B + M V)'
    for (int k = 0; k <= nth; k++) solve_Ut(R, V.col(k));
    for (int i = 0; i < m; i++) {
        double *mi = p.Mt.col(i), *di = p.d.col(i);
        solve_Ut(R, mi);
        for (int k = 0; k <= nth; k++) di[k] += dot(mi, V.col(k), n);
        const double s = norm2(mi, n);
        p.norm_factors[i] = s;
        if (s > 0) {
            for (int j = 0; j < n; j++) mi[j] /= s;
            for (int k = 0; k <= nth; k++) di[k] /= s;
        }
    }
    p.K = Mat(m, m);
    for (int j = 0; j < m; j++)
        for (int i = 0; i <= j; i++) p.K(i, j) = p.K(j, i) = dot(p.Mt.col(i), p.Mt.col(j), n);
    Vec x(n);
    for (int i = 0; i < m; i++) {
        std::copy_n(p.Mt.col(i), n, x.data());
        solve_U(R, x.data());
        for (int k = 0; k < nz; k++) p.HinvAt(k, i) = x[p.out[k]];
    }
    for (int l = 0; l <= nth; l++) {
        solve_U(R, V.col(l));
        for (int k = 0; k < nz; k++) p.HinvF(l, k) = -V(p.out[k], l);
    }
    return PDAQP_SOLVED;
}

bool normalize_theta(const Theta &T, const Vec &center, const Vec &width, Theta &Tn) {
    const int nth = int(center.size());
    Tn.lb.assign(nth, -1.0); Tn.ub.assign(nth, 1.0);
    Tn.A = Mat(nth, 0); Tn.b.clear();
    Vec a(nth);
    for (int i = 0; i < T.A.c; i++) {
        const double b = T.b[i] - dot(T.A.col(i), center.data(), nth);
        for (int k = 0; k < nth; k++) a[k] = T.A(k, i) * width[k];
        const double s = norm2(a.data(), nth);
        if (s > 1e-12) {
            for (double &v : a) v /= s;
            Tn.A.append_col(a.data());
            Tn.b.push_back(b / s);
        } else if (b < -1e-12) return false;
    }
    return true;
}

pdaqp_status solve(const pdaqp_problem &prob, const pdaqp_theta &t, const pdaqp_options &o, pdaqp_solution &sol) {
    const auto t0 = Clock::now();
    pdaqp_status &status = sol.info.status;
    QP qp;
    Theta T, Tn;
    std::vector<int> stage_ids, mirror;
    if ((status = load_problem(prob, t, o, qp, T, sol.constraint_ids, stage_ids, sol.params)) != PDAQP_SOLVED) return status;
    if (qp.m() > 4096) return status = PDAQP_UNSUPPORTED;
    DAQPSettings unused;
    if ((o.n_daqp_settings > 0 && (!o.daqp_setting_names || !o.daqp_setting_values)) || (o.n_AS0 > 0 && !o.AS0) ||
        !set_daqp_settings(unused, o.n_daqp_settings, o.daqp_setting_names, o.daqp_setting_values))
        return status = PDAQP_INVALID_INPUT;
    for (int k = 0; k < o.n_AS0; k++) if (o.AS0[k] < 0 || o.AS0[k] >= qp.m()) return status = PDAQP_INVALID_INPUT;
    Problem &p = sol.prob;
    Vec width;
    if ((status = setup_problem(qp, T, p, sol.center, width)) != PDAQP_SOLVED) return status;
    sol.scaling.resize(p.nth);
    for (int k = 0; k < p.nth; k++) sol.scaling[k] = 1 / width[k];
    sol.info.nth = p.nth;
    sol.info.n_parameters = sol.params.n;
    sol.info.n_out = int(p.out.size());
    sol.info.n_constraints = p.m;
    sol.info.problem_type = p.kind == Kind::LDP ? 0 : p.kind == Kind::QP ? 1 : 2;
    if (!normalize_theta(T, sol.center, width, Tn)) return status = PDAQP_EMPTY_PARAMETER_REGION;
    if (p.m == 0 && p.kind == Kind::QP) return status = PDAQP_UNBOUNDED;
    sol.info.symmetric = mirrored_constraints(p, Tn, mirror);

    const auto t1 = Clock::now();
    auto finish = [&] {
        sol.info.n_regions = (long long)sol.regions.size();
        sol.info.total_time = seconds_since(t0);
        return status;
    };
    // Exploit the stages of the constraints
    StagewiseSolver stages;
    if (o.n_AS0 < 0 && p.kind == Kind::LDP && std::count(p.is_equality.begin(), p.is_equality.end(), 1) == 0) {
        auto solver = [&](double max_work, StagewiseResult &r) {
            return stagewise(qp, T, p, Tn, stage_ids, o, sol.info.symmetric ? mirror : std::vector<int>(), t1, max_work, r);
        };
        StagewiseResult r;
        if (prob.stage_ids) {
            if (solver(INFINITY, r)) { store(r, t1, sol); return finish(); }
        } else if (o.detect_stages && detect_stages(qp.A, stage_ids) &&
                   *std::max_element(stage_ids.begin(), stage_ids.end()) > 1) stages = solver;
    }
    std::vector<char> AS0;
    if (o.n_AS0 >= 0) {
        AS0.assign(p.m, 0);
        for (int k = 0; k < o.n_AS0; k++) AS0[o.AS0[k]] = 1;
        for (int i = 0; i < p.m; i++) if (p.is_equality[i]) AS0[i] = 1;
    } else if (p.m > 0 && (status = initial_active_set(p, Tn, AS0)) != PDAQP_SOLVED) return finish();
    if (p.m <= 64) explore<1>(p, Tn, AS0, o, stages, t1, sol);
    else if (p.m <= 128) explore<2>(p, Tn, AS0, o, stages, t1, sol);
    else if (p.m <= 256) explore<4>(p, Tn, AS0, o, stages, t1, sol);
    else if (p.m <= 512) explore<8>(p, Tn, AS0, o, stages, t1, sol);
    else if (p.m <= 1024) explore<16>(p, Tn, AS0, o, stages, t1, sol);
    else explore<64>(p, Tn, AS0, o, stages, t1, sol);
    return finish();
}
} // namespace pdaqp
