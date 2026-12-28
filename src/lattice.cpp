// Lattice expressions in the leaves of binary search trees (port of lattice.jl)
//
// The solution is continuous and piecewise affine, so in a cell with a few control laws each output can be written as
//   max_t min_{j in t} f_j(th)     or     min_t max_{j in t} f_j(th),
// where f_j are control laws. A leaf can then contain several regions with different laws, which gives fewer nodes and
// halfplanes. See, e.g., Xu et al. "Error-free approximation of explicit linear MPC through lattice piecewise affine
// expression" (arXiv 2110.00201). An expression is only used in a leaf if LPs prove that it is correct in the entire cell.
#include "internal.hpp"
#include <atomic>
#include <map>
#include <numeric>

namespace pdaqp {
namespace {
using Term = std::vector<int>; // (sorted while searching for expressions)
bool contains(const Term &t, int j) { return std::find(t.begin(), t.end(), j) != t.end(); }
bool is_subset(const Term &a, const Term &b) { return std::includes(b.begin(), b.end(), a.begin(), a.end()); }
void insert_sorted(Term &t, int j) { t.insert(std::lower_bound(t.begin(), t.end(), j), j); }
int n_laws(const std::vector<Term> &T) { return int(Lattice{false, T}.laws().size()); }
} // namespace

std::vector<int> Lattice::laws() const {
    std::vector<int> ids;
    for (const auto &t : terms) ids.insert(ids.end(), t.begin(), t.end());
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    return ids;
}

LatticeBuilder::LatticeBuilder(const std::vector<Region> &CRs, std::vector<const Mat *> fbs, const std::vector<int> &fb_ids,
                               const Mat &lims, int max_laws, int max_rows, double tol, const Problem &p)
    : CRs(CRs), p(p), fbs(std::move(fbs)), fb_ids(fb_ids), lims(lims), max_laws(max_laws), max_rows(max_rows), tol(tol),
      nth(CRs[0].A.r), nz(CRs[0].z.c), nf(int(this->fbs.size())) {
    // (the solution might be created from data that does not contain the problem)
    can_solve = p.kind == Kind::LDP && p.Mt.c == p.m && p.d.c == p.m && p.d.r == nth + 1 && p.K.c == p.m && p.HinvAt.c == p.m && p.n > 0;
    // Laws that are equal, where candidates are found by sorting on the sum of the coefficients
    rep.resize(size_t(nf) * nz); side.assign(size_t(nf) * nz, 0); free_laws.resize(nf);
    std::vector<int> order(nf);
    Vec key(nf);
    for (int k = 0; k < nz; k++) {
        for (int f = 0; f < nf; f++) key[f] = std::accumulate(law(f, k), law(f, k) + nth + 1, 0.0);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return key[a] < key[b]; });
        std::vector<int> reps;
        for (int f : order) {
            reps.erase(std::remove_if(reps.begin(), reps.end(), [&](int r) { return key[f] - key[r] > (nth + 1) * tol; }), reps.end());
            const auto it = std::find_if(reps.begin(), reps.end(), [&](int r) { return is_same(law(f, k), law(r, k)); });
            const int r = it == reps.end() ? f : *it;
            if (r == f) reps.push_back(f);
            rep[size_t(f) * nz + k] = r;
            if (lims.v.empty()) continue;
            const double *x = law(f, k);
            if (std::any_of(x, x + nth, [&](double a) { return std::fabs(a) > tol; })) continue;
            side[size_t(f) * nz + k] = std::fabs(x[nth] - lims(k, 1)) <= tol ? 1 : std::fabs(x[nth] - lims(k, 0)) <= tol ? -1 : 0;
        }
    }
    for (int f = 0; f < nf; f++)
        for (int k = 0; k < nz; k++) if (side_of(f, k) == 0) free_laws[f].push_back(rep_of(f, k) * nz + k);
}
bool LatticeBuilder::is_same(const double *a, const double *b) const {
    for (int l = 0; l <= nth; l++) if (!(std::fabs(a[l] - b[l]) <= tol)) return false;
    return true;
}
Leaf LatticeBuilder::single_law_leaf(int f) const {
    Leaf leaf(nz);
    for (int k = 0; k < nz; k++) leaf[k].terms = {{rep_of(f, k)}};
    return leaf;
}

// Feedback that is optimal at th. Also works in regions that are missing in the solution
bool LatticeBuilder::solve_law(const Vec &th, Mat &z) const {
    if (!can_solve) return false;
    Vec bu(p.m);
    std::vector<int> sense(p.m, 0), AS;
    for (int i = 0; i < p.m; i++) {
        bu[i] = dot(p.d.col(i), th.data(), nth) + p.d(nth, i);
        if (p.is_equality[i]) sense[i] = DAQP_ACTIVE + DAQP_IMMUTABLE;
    }
    Model::Extra extra;
    extra.primal_tol = 1e-9; // (a larger tolerance ignores constraints that are only active in thin regions)
    Model qp(p.Mt, bu, {}, sense, extra);
    if (qp.solve() != DAQP_EXIT_OPTIMAL) return false;
    for (int i = 0; i < p.m; i++) if (p.is_equality[i] || qp.lam[i] > 1e-9) AS.push_back(i);
    const int na = int(AS.size());
    z = p.HinvF;
    if (na > p.n) return false;
    Mat U(na, na);
    for (int j = 0; j < na; j++) for (int i = 0; i < na; i++) U(i, j) = p.K(AS[i], AS[j]);
    if (!cholesky(U.v.data(), na)) return false;
    for (int i = 0; i < na; i++) if (U(i, i) < 1e-6) return false;
    Vec x(na);
    for (int l = 0; l <= nth; l++) {
        for (int i = 0; i < na; i++) x[i] = p.d(l, AS[i]);
        solve_Ut(U, x.data());
        solve_U(U, x.data());
        for (int k = 0; k < nz; k++) for (int i = 0; i < na; i++) z(l, k) += p.HinvAt(k, AS[i]) * x[i];
    }
    return true;
}

// Find a law for sgn*(output k) that is above the solution at x, but not at y. Since the solution is continuous there is
// such a law on the line from x to y (where the solution crosses the line between its values at x and y).
// Returns the number of the law, where new laws are added to laws, or -1 if no law was found.
int LatticeBuilder::missing_law(std::vector<Mat> &laws, const Vec &x, const Vec &y, int k, double sgn) const {
    const double lo = lims.v.empty() ? -INFINITY : lims(k, 0), hi = lims.v.empty() ? INFINITY : lims(k, 1);
    auto value = [&](const Mat &F, const Vec &th) { return dot(F.col(k), th.data(), nth) + F(nth, k); };
    auto clip = [&](double v) { return std::min(std::max(v, lo), hi); };
    Mat F;
    if (!solve_law(x, F)) return -1;
    const double zx = sgn * clip(value(F, x));
    if (!solve_law(y, F)) return -1;
    const double zy = sgn * clip(value(F, y));
    double t0 = 0, t1 = 1;
    Vec th(nth);
    for (int iter = 0; iter < 45; iter++) {
        const double t = (t0 + t1) / 2;
        for (int l = 0; l < nth; l++) th[l] = (1 - t) * x[l] + t * y[l];
        if (!solve_law(th, F)) return -1;
        const double *f = F.col(k);
        if (sgn * value(F, x) >= zx - 0.9 * tol && sgn * value(F, y) <= zy + 0.9 * tol &&
            std::any_of(f, f + nth, [&](double a) { return std::fabs(a) > tol; })) {
            for (int j = 0; j < nf; j++) if (is_same(law(j, k), f)) return rep_of(j, k);
            for (size_t q = 0; q < laws.size(); q++) if (is_same(laws[q].col(k), f)) return nf + int(q);
            laws.push_back(F);
            return nf + int(laws.size()) - 1;
        }
        (sgn * clip(value(F, th)) > (1 - t) * zx + t * zy ? t0 : t1) = t;
    }
    return -1;
}

// Finds terms such that max_t min_{j in t} sgn*f_j = sgn*z (for output k) in the regions regs. (sgn = -1 gives min-max.)
// Terms are added until there are no points where the expression is too low, and are only added if they are never too high.
// The margin in the comparisons is given by the tolerance for when two laws are seen as equal, and by the tolerance in th
// (multiplied by the gain) when solving the feasibility problems.
// Laws from other parts of the solution are added to S if needed (for example, if there are thin regions that are missing).
struct LatticeBuilder::TermSearch {
    static constexpr double TH_TOL = 5e-8;
    static constexpr int MAX_LPS = 200, MAX_TRIES = 20;
    enum Result { NONE, FOUND, UNDECIDED };
    const LatticeBuilder &b;
    FeasWorkspace &ws; // (starts with the nbr halfplanes that define the cell)
    const std::vector<int> &regs;
    const std::vector<const double *> &points;
    std::vector<Mat> &new_laws;
    const int k, nbr, nth;
    const double sgn, tol;
    Term S;
    std::vector<int> own, g, side; // Law in each region, and if it is given by clipping (then the expression only has to
                                   // be above/below the limit)
    std::vector<int> other_laws;
    std::vector<Term> T;

    TermSearch(const LatticeBuilder &b, FeasWorkspace &ws, const std::vector<int> &regs, const std::vector<const double *> &points,
               std::vector<Mat> &new_laws, int k, int nbr, double sgn, const Term &S)
        : b(b), ws(ws), regs(regs), points(points), new_laws(new_laws), k(k), nbr(nbr), nth(b.nth), sgn(sgn), tol(b.tol), S(S) {
        for (int i : regs) {
            const int f = b.fb_ids[i], r = b.rep_of(f, k);
            const bool in_S = contains(S, r);
            own.push_back(r); g.push_back(in_S ? r : f);
            side.push_back(in_S ? 0 : int(sgn) * b.side_of(f, k));
        }
    }
    const double *law(int j) const { return j < b.nf ? b.law(j, k) : new_laws[j - b.nf].col(k); }
    double value(int j, const Vec &th) const { return sgn * (dot(law(j), th.data(), nth) + law(j)[nth]); }

    int set_region(int n) {
        const Region &cr = b.CRs[regs[n]];
        std::copy(cr.A.v.begin(), cr.A.v.end(), ws.A.col(nbr));
        std::copy(cr.b.begin(), cr.b.end(), ws.b.begin() + nbr);
        return nbr + cr.A.c;
    }
    // Add the constraint sgn*(law_p-law_q) <= -tol after the first m. Returns the number of added constraints (-1 if impossible)
    int add_below(int p, int q, int m) {
        const double *x = law(p), *y = law(q);
        double n = 0;
        for (int l = 0; l < nth; l++) n += (x[l] - y[l]) * (x[l] - y[l]);
        n = std::sqrt(n);
        const double c = sgn * (x[nth] - y[nth]);
        if (n < 1e-9) return c <= -tol ? 0 : -1;
        for (int l = 0; l < nth; l++) ws.A(l, m) = sgn * (x[l] - y[l]) / n;
        ws.b[m] = (-tol - c) / n - TH_TOL;
        return 1;
    }
    // The center of the largest ball (if this could be computed, and the radius is positive)
    bool get_center(int m, Vec &c, double min_radius = 0) const { return largest_ball({{&ws.A, &ws.b, m}}, c) > min_radius; }

    // Find a point where min_{j in t} f_j is above the solution, and its region
    bool find_violation(const Term &t, Vec &th, int &n) {
        for (n = 0; n < int(regs.size()); n++) {
            if (side[n] == 1 || contains(t, own[n])) continue;
            int m = set_region(n);
            bool possible = true;
            for (int j : t) {
                const int added = add_below(g[n], j, m);
                if (!(possible = added >= 0)) break;
                m += added;
            }
            if (!possible || !ws.is_nonempty(m)) continue;
            th.assign(ws.point(), ws.point() + nth);
            Vec c;
            if (get_center(m, c)) { c.resize(nth); th = c; }
            return true;
        }
        return false;
    }
    // If the term t, for the solution g0 at th, is too high at the point y in region n: try to add a law that is above the
    // solution at th, but not at that point
    bool repair_term(Term &t, const Vec &th, int g0, Vec y, int n) {
        if (other_laws.empty())
            for (int f = 0; f < b.nf; f++)
                if (b.rep_of(f, k) == f && b.side_of(f, k) == 0 && !contains(S, f)) other_laws.push_back(f);
        std::vector<int> cands;
        for (int j : other_laws) if (value(j, th) - value(g0, th) >= -0.9 * tol && !contains(t, j)) cands.push_back(j);
        for (int iter = 0; iter < MAX_TRIES; iter++) {
            const double zy = value(g[n], y);
            cands.erase(std::remove_if(cands.begin(), cands.end(), [&](int j) { return !(value(j, y) - zy <= 0.9 * tol); }), cands.end());
            if (cands.empty()) {
                const int j = b.missing_law(new_laws, th, y, k, sgn);
                if (j < 0 || contains(t, j)) return false;
                cands.push_back(j);
            }
            // (the law that is closest to the solution at th is probably from a nearby region)
            const int j = *std::min_element(cands.begin(), cands.end(), [&](int a, int c) { return value(a, th) < value(c, th); });
            if (!contains(S, j) && int(S.size()) >= b.max_laws) return false;
            Term t2 = t;
            insert_sorted(t2, j);
            if (find_violation(t2, y, n)) continue;
            if (!contains(S, j)) insert_sorted(S, j);
            t = t2;
            return true;
        }
        return false;
    }
    bool contains_term(const Term &t) const { return std::any_of(T.begin(), T.end(), [&](const Term &q) { return is_subset(q, t); }); }
    // Add the term with all laws that are above the solution g0 at the point th
    bool add_term(const Vec &th, int g0) {
        Term t;
        for (int j : S) {
            double d = 0;
            for (int l = 0; l <= nth; l++) d += (law(j)[l] - law(g0)[l]) * (law(j)[l] - law(g0)[l]);
            if (value(j, th) - value(g0, th) >= -0.9 * (tol + TH_TOL * std::sqrt(d))) t.push_back(j);
        }
        // (a term that contains another term does not change the expression => stop, since this would be repeated forever)
        if (t.empty() || contains_term(t)) return false;
        Vec y;
        int n;
        if (find_violation(t, y, n) && (!repair_term(t, th, g0, y, n) || contains_term(t))) return false;
        T.erase(std::remove_if(T.begin(), T.end(), [&](const Term &q) { return is_subset(t, q); }), T.end());
        T.push_back(t);
        return T.size() <= 255;
    }
    // Find a point in region n where all terms are below the solution
    Result uncovered_point(int n, Vec &th) {
        const int m0 = set_region(n);
        if (T.empty()) {
            const bool ok = get_center(m0, th);
            th.resize(nth);
            return ok ? FOUND : UNDECIDED;
        }
        const Vec &p = b.CRs[regs[n]].th;
        if (int(p.size()) == nth) {
            std::vector<std::pair<double, Term>> order;
            const double z = value(g[n], p);
            for (const Term &t : T)
                order.push_back({-double(std::count_if(t.begin(), t.end(), [&](int j) { return value(j, p) - z >= -1e-9; })) / double(t.size()), t});
            std::stable_sort(order.begin(), order.end(), [](const auto &x, const auto &y) { return x.first < y.first; });
            for (size_t q = 0; q < T.size(); q++) T[q] = order[q].second;
        }
        int n_lps = 0;
        bool found = false;
        // Select a law that is below the solution from each term. Returns true when a point is found (or if it is undecided)
        std::function<bool(size_t, int)> search = [&](size_t q, int m) {
            if (q == T.size()) return true;
            for (int j : T[q]) {
                if (j == own[n]) continue;
                if (m >= ws.A.c) return true;
                const int added = add_below(j, g[n], m);
                if (added < 0) continue;
                if (++n_lps > MAX_LPS) return true;
                if (!ws.is_nonempty(m + added)) continue;
                if (q + 1 == T.size()) {
                    th.assign(ws.point(), ws.point() + nth);
                    found = true;
                    Vec c;
                    if (get_center(m + added, c)) { c.resize(nth); th = c; }
                }
                if (search(q + 1, m + added)) return true;
            }
            return false;
        };
        if (!search(0, m0)) return NONE;
        return found && n_lps <= MAX_LPS ? FOUND : UNDECIDED;
    }
    bool run() {
        Vec th;
        // Start with the terms at known points
        for (int n = 0; n < int(regs.size()); n++) {
            if (side[n] == -1 || !points[n]) continue;
            const Vec p(points[n], points[n] + nth);
            const double z = value(g[n], p);
            if (std::any_of(T.begin(), T.end(), [&](const Term &t) {
                return std::all_of(t.begin(), t.end(), [&](int j) { return value(j, p) - z >= -0.9 * tol; }); })) continue;
            if (!get_center(set_region(n), th, 1e-9)) continue;
            th.resize(nth);
            add_term(th, g[n]);
        }
        for (int n = 0; n < int(regs.size()); n++) {
            if (side[n] == -1) continue; // (given by clipping if the expression is too low)
            while (true) {
                const Result r = uncovered_point(n, th);
                if (r == NONE) break;
                if (r == UNDECIDED || !add_term(th, g[n])) return false;
            }
        }
        if (T.empty()) T.push_back(S);
        // Remove laws that are not needed (the expression only becomes larger => still covers all regions)
        auto n_terms = [&](int j) { return std::count_if(T.begin(), T.end(), [&](const Term &t) { return contains(t, j); }); };
        std::vector<std::pair<long, int>> order;
        for (int j : S) order.push_back({long(n_terms(j)), j});
        std::sort(order.begin(), order.end());
        for (const auto &o : order)
            for (Term &q : T) {
                if (!contains(q, o.second) || q.size() < 2) continue;
                Term t = q;
                t.erase(std::find(t.begin(), t.end(), o.second));
                int n;
                if (!find_violation(t, th, n)) q = t;
            }
        std::sort(T.begin(), T.end());
        T.erase(std::unique(T.begin(), T.end()), T.end());
        std::vector<Term> kept;
        for (const Term &t : T)
            if (!std::any_of(T.begin(), T.end(), [&](const Term &q) { return q != t && is_subset(q, t); })) kept.push_back(t);
        T = kept;
        return T.size() <= 255;
    }
};

// To limit the worst-case time, this returns false if depth + number of laws is more than max_rows (this is not checked for
// leaves with few laws, since splitting these gives longer paths)
bool LatticeBuilder::find_leaf(FeasWorkspace &ws, const std::vector<int> &regs, const Mat &Ac, const Vec &bc,
                               const std::vector<const double *> &points, Candidate &out) const {
    const int nbr = Ac.c;
    auto is_slow = [&](int n) { return nbr + n > max_rows && n > 3 * nz; };
    std::vector<int> fs;
    for (int i : regs) fs.push_back(fb_ids[i]);
    std::sort(fs.begin(), fs.end());
    fs.erase(std::unique(fs.begin(), fs.end()), fs.end());
    std::vector<Term> laws(nz);
    int total = 0;
    for (int k = 0; k < nz; k++) {
        // Saturated outputs are given by the clipping => no laws are needed for these
        Term S, saturated;
        for (int f : fs) (side_of(f, k) == 0 ? S : saturated).push_back(rep_of(f, k));
        const bool all_saturated = S.empty();
        if (all_saturated) S = saturated;
        std::sort(S.begin(), S.end());
        S.erase(std::unique(S.begin(), S.end()), S.end());
        if (int(S.size()) > (all_saturated ? 1 : max_laws)) return false;
        total += int(S.size());
        laws[k] = S;
    }
    // Make sure that the constraints fit in the workspace (each term gives at most one constraint, see uncovered_point)
    int max_len = 0;
    for (int i : regs) max_len = std::max(max_len, CRs[i].A.c);
    if (is_slow(total) || nbr + max_len + max_laws + 1 > ws.A.c) return false;
    std::copy(Ac.v.begin(), Ac.v.end(), ws.A.v.begin());
    std::copy(bc.begin(), bc.end(), ws.b.begin());
    out.leaf.assign(nz, {});
    out.laws.clear();
    for (int k = 0; k < nz; k++) {
        const Term &S = laws[k];
        if (S.size() == 1 && std::all_of(fs.begin(), fs.end(), [&](int f) { return rep_of(f, k) == S[0]; })) {
            out.leaf[k].terms = {S};
            continue;
        }
        // Use the expression that requires the least memory
        double best = INFINITY;
        for (double sgn : {1.0, -1.0}) {
            TermSearch s(*this, ws, regs, points, out.laws, k, nbr, sgn, S);
            if (!s.run()) continue;
            const double cost = 2 * n_laws(s.T) + ((max_laws + 7) / 8) * double(s.T.size());
            if (cost >= best) continue;
            best = cost;
            out.leaf[k] = {sgn < 0, s.T};
        }
        if (std::isinf(best)) return false;
    }
    total = 0; // (laws might have been added)
    for (const Lattice &l : out.leaf) total += int(l.laws().size());
    return !is_slow(total);
}

// Order the terms, and their laws, to evaluate few laws on average at the points in the columns of P (sgn*law for each law)
static Lattice order_lattice(const Lattice &l, const std::vector<int> &ids, const Mat &V, double lo, double hi) {
    const int n = int(ids.size());
    using Order = std::vector<int>; // of the laws
    std::vector<char> evaluated(n);
    auto sorted = [&](std::vector<Term> T, const Order &order) {
        std::vector<int> rank(n);
        for (int i = 0; i < n; i++) rank[order[i]] = i;
        for (Term &t : T) std::sort(t.begin(), t.end(), [&](int a, int b) { return rank[a] < rank[b]; });
        return T;
    };
    // Number of laws that are evaluated in the generated code, where the laws are stored in the order that they appear in T
    auto cost = [&](std::vector<Term> T) {
        Order order;
        for (const Term &t : T) for (int i : t) if (!contains(order, i)) order.push_back(i);
        T = sorted(T, order);
        long total = 0;
        for (int c = 0; c < V.c; c++) {
            const double *v = V.col(c);
            std::fill(evaluated.begin(), evaluated.end(), 0);
            double val = lo;
            for (const Term &t : T) {
                if (!(val < hi)) break;
                double term = hi;
                for (int i : t) if (evaluated[i]) term = std::min(term, v[i]);
                for (int i : t) {
                    if (evaluated[i]) continue;
                    if (!(term > val)) break;
                    evaluated[i] = 1;
                    total++;
                    term = std::min(term, v[i]);
                }
                val = std::max(val, term);
            }
        }
        return total;
    };
    auto move = [](auto x, size_t a, size_t b) {
        const auto e = x[a];
        x.erase(x.begin() + a);
        x.insert(x.begin() + b, e);
        return x;
    };
    // Start with high terms and low laws, and then move terms and laws as long as this reduces the cost
    Vec sums(n, 0.0);
    for (int c = 0; c < V.c; c++) for (int i = 0; i < n; i++) sums[i] += V(i, c);
    Order order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return sums[a] < sums[b]; });
    std::vector<std::pair<double, Term>> terms;
    for (const Term &t : l.terms) {
        Term s;
        for (int f : t) s.push_back(int(std::lower_bound(ids.begin(), ids.end(), f) - ids.begin()));
        double sum = 0;
        for (int c = 0; c < V.c; c++) {
            double v = INFINITY;
            for (int i : s) v = std::min(v, V(i, c));
            sum += v;
        }
        terms.push_back({-sum, s});
    }
    std::stable_sort(terms.begin(), terms.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
    std::vector<Term> T;
    for (const auto &t : terms) T.push_back(t.second);
    long best = cost(sorted(T, order));
    for (int iter = 0; iter < 3; iter++) {
        const long old = best;
        for (size_t a = 0; a < T.size() && T.size() <= 16; a++)
            for (size_t b = 0; b < T.size(); b++) {
                if (a == b) continue;
                const auto T2 = move(T, a, b);
                const long c = cost(sorted(T2, order));
                if (c < best) { T = T2; best = c; }
            }
        for (int a = 0; a < n; a++)
            for (int b = 0; b < n; b++) {
                if (a == b) continue;
                const Order order2 = move(order, a, b);
                const long c = cost(sorted(T, order2));
                if (c < best) { order = order2; best = c; }
            }
        if (best == old) break;
    }
    Lattice out{l.is_minmax, sorted(T, order)};
    for (Term &t : out.terms) for (int &i : t) i = ids[i];
    return out;
}

void order_leaves(std::vector<Leaf> &leaves, const std::vector<std::vector<int>> &leaf_points, const Mat &points, const Mat &laws,
                  const Mat &lims, int nt) {
    const int nth = points.r, nz = int(leaves[0].size());
    // (an expression that is used in several leaves should have the same order in all of them, since it is only stored once)
    struct Item { int k; Lattice l; std::vector<int> pts; };
    std::vector<Item> items;
    std::map<std::pair<int, Lattice>, int> item_ids;
    for (size_t i = 0; i < leaves.size(); i++)
        for (int k = 0; k < nz; k++) {
            const auto it = item_ids.emplace(std::make_pair(k, leaves[i][k]), int(items.size()));
            if (it.second) items.push_back({k, leaves[i][k], {}});
            std::vector<int> &pts = items[it.first->second].pts;
            for (size_t q = 0; q < leaf_points[i].size() && pts.size() < 200; q++) pts.push_back(leaf_points[i][q]);
        }
    std::atomic<size_t> next{0};
    run_threads(nt, [&](int) {
        for (size_t i; (i = next++) < items.size();) {
            Item &x = items[i];
            const std::vector<int> ids = x.l.laws();
            if (ids.size() == 1 || x.pts.empty()) continue;
            const double sgn = x.l.is_minmax ? -1 : 1;
            double lo = lims.v.empty() ? -1e30 : lims(x.k, 0), hi = lims.v.empty() ? 1e30 : lims(x.k, 1);
            if (x.l.is_minmax) { std::swap(lo, hi); lo = -lo; hi = -hi; }
            Mat V(int(ids.size()), int(x.pts.size()));
            for (int c = 0; c < V.c; c++)
                for (int j = 0; j < V.r; j++) {
                    const double *f = laws.col(ids[j] * nz + x.k);
                    V(j, c) = sgn * (dot(f, points.col(x.pts[c]), nth) + f[nth]);
                }
            x.l = order_lattice(x.l, ids, V, lo, hi);
        }
    });
    for (Leaf &leaf : leaves)
        for (int k = 0; k < nz; k++) leaf[k] = items[item_ids.at({k, leaf[k]})].l;
}

// Evenly distributed parameters in the regions (from a Kronecker sequence of length n, and points in the regions), and the
// number of points from the sequence in each region
Mat sample_parameters(const std::vector<Region> &CRs, int mirror_id, int nt, Vec &n_points) {
    const int nth = CRs[0].A.r, n = 4000, nR = int(CRs.size());
    double phi = 2;
    for (int i = 0; i < 50; i++) phi = std::pow(1 + phi, 1.0 / (nth + 1));
    Mat P(nth, n);
    std::vector<int> region(n, -1);
    std::atomic<int> next{0};
    run_threads(nt, [&](int) {
        for (int i; (i = next++) < n;) {
            double *th = P.col(i), a = 1;
            for (int l = 0; l < nth; l++) {
                a /= phi;
                th[l] = 2 * std::fmod(0.5 + (i + 1) * a, 1.0) - 1;
                if (l == mirror_id) th[l] = std::fabs(th[l]);
            }
            for (int r = 0; r < nR && region[i] < 0; r++) {
                bool inside = true;
                for (int q = 0; q < CRs[r].A.c && inside; q++) inside = dot(CRs[r].A.col(q), th, nth) <= CRs[r].b[q];
                if (inside) region[i] = r;
            }
        }
    });
    n_points.assign(nR, 0.0);
    Mat out(nth, 0);
    for (int i = 0; i < n; i++) if (region[i] >= 0) { out.append_col(P.col(i)); n_points[region[i]]++; }
    for (const Region &cr : CRs) out.append_col(cr.th.data());
    return out;
}
} // namespace pdaqp
