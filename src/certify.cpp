// Certification of binary search trees (port of treecert.jl). The tree is traversed while keeping track of the regions
// that intersect the cell of each node. In the leaves, the error is maximized over the intersection of the cell and each
// region by solving LPs.
#include "internal.hpp"
#include <atomic>
#include <map>
#include <memory>
#include <numeric>

namespace pdaqp {
namespace {
struct Node {
    int id;
    Mat A; // The cell is A'th <= b
    Vec b;
    std::vector<int> regs;
};
// Numbers with ~32 digits, represented by the sum of two doubles
struct Quad {
    double hi = 0, lo = 0;
    Quad() = default;
    Quad(double x) : hi(x) {}
    Quad(double a, double b) { hi = a + b; const double t = hi - a; lo = (a - (hi - t)) + (b - t); }
    Quad operator-() const { Quad x; x.hi = -hi; x.lo = -lo; return x; }
};
Quad normalized(double hi, double lo) { Quad x; x.hi = hi + lo; x.lo = lo - (x.hi - hi); return x; } // (|hi| >= |lo|)
Quad operator+(const Quad &a, const Quad &b) {
    const Quad s(a.hi, b.hi), t(a.lo, b.lo), u = normalized(s.hi, s.lo + t.hi);
    return normalized(u.hi, u.lo + t.lo);
}
Quad operator-(const Quad &a, const Quad &b) { return a + (-b); }
Quad operator*(const Quad &a, const Quad &b) {
    const double p = a.hi * b.hi;
    return normalized(p, std::fma(a.hi, b.hi, -p) + (a.hi * b.lo + a.lo * b.hi));
}
Quad operator/(const Quad &a, const Quad &b) {
    const double q1 = a.hi / b.hi;
    const Quad r = a - b * Quad(q1);
    const double q2 = r.hi / b.hi, q3 = (r - b * Quad(q2)).hi / b.hi;
    return normalized(q1, q2) + Quad(q3);
}
struct Result {
    double max_error = 0;
    int leaf = -1, output = -1, region = -1;
    long long n_leaves = 0, n_pairs = 0;
    Vec th;
    Mat A; Vec b; // the cell with the largest error
};

struct Certifier {
    const pdaqp_tree &tree;
    const double eps, tol;
    std::vector<Region> CRs; // (with normalized halfplanes)
    Mat hps, fbs, lims;
    int nth, nz, N;

    Certifier(const pdaqp_tree &t, const pdaqp_solution &sol, double eps, double tol)
        : tree(t), eps(eps), tol(tol), CRs(sol.regions), hps(t.halfplanes), fbs(t.feedbacks), lims(t.n_out, 2),
          nth(t.nth), nz(t.n_out), N(int(t.hp_list.size())) {
        if (t.mirror_id >= 0) // th and the mirrored th use the same cell => also compare with mirrored regions
            for (size_t i = 0, n = CRs.size(); i < n; i++) {
                Region cr = CRs[i];
                for (double &x : cr.A.v) x = -x;
                for (int k = 0; k < nz; k++) cr.z(nth, k) = 2 * t.out_center[k] - cr.z(nth, k);
                CRs.push_back(std::move(cr));
            }
        for (Region &cr : CRs)
            for (int i = 0; i < cr.A.c; i++) {
                const double s = norm2(cr.A.col(i), nth);
                if (s == 0) continue;
                for (int l = 0; l < nth; l++) cr.A(l, i) /= s;
                cr.b[i] /= s;
            }
        auto normalize = [&](double *x, double sign) { // (inverse of denormalize in tree.cpp)
            for (int l = 0; l < nth; l++) { x[nth] -= sign * sol.center[l] * x[l]; x[l] /= sol.scaling[l]; }
        };
        for (int h = 0; h < hps.c; h++) {
            normalize(hps.col(h), 1);
            const double s = norm2(hps.col(h), nth);
            for (int l = 0; l <= nth; l++) hps(l, h) /= s;
        }
        for (int k = 0; k < fbs.c; k++) normalize(fbs.col(k), -1);
        for (int k = 0; k < nz; k++)
            for (int s = 0; s < 2; s++) {
                lims(k, s) = s == 0 ? -INFINITY : INFINITY;
                if (!t.clipping.v.empty() && std::fabs(t.clipping(k, s)) < 1e29) lims(k, s) = t.clipping(k, s);
            }
    }

    // The two children of an internal node
    void split(Node &&node, FeasWorkspace &ws, std::vector<Node> &out) const {
        const double *h = hps.col(tree.hp_list[node.id]);
        const int mc = node.A.c;
        for (double sgn : {1.0, -1.0}) { // below, above
            Node child{tree.children[2 * size_t(node.id) + (sgn > 0)], node.A, node.b, {}};
            Vec a(nth);
            for (int l = 0; l < nth; l++) a[l] = sgn * h[l];
            // Does the region have points in the child? (everything is shrunk by eps)
            std::copy(node.A.v.begin(), node.A.v.end(), ws.A.col(1));
            for (int i = 0; i < mc; i++) ws.b[1 + i] = node.b[i] - eps;
            std::copy_n(a.data(), nth, ws.A.col(0));
            ws.b[0] = sgn * h[nth] - eps;
            for (int r : node.regs) {
                const Region &cr = CRs[r];
                std::copy(cr.A.v.begin(), cr.A.v.end(), ws.A.col(1 + mc));
                for (int i = 0; i < cr.A.c; i++) ws.b[1 + mc + i] = cr.b[i] - eps;
                if (ws.is_nonempty(1 + mc + cr.A.c)) child.regs.push_back(r);
            }
            child.A.append_col(a.data());
            child.b.push_back(sgn * h[nth]);
            out.push_back(std::move(child));
        }
    }

    // Lower bound on c'th over the intersection of the cell and region r (infinite if this is empty). th is the point where
    // it is attained, and is empty if no such point was found.
    double minimize(FeasWorkspace &ws, const Vec &c, const Node &node, int r, Vec &th) const {
        const Region &cr = CRs[r];
        Mat A = node.A;
        Vec b = node.b;
        A.v.insert(A.v.end(), cr.A.v.begin(), cr.A.v.end());
        A.c += cr.A.c;
        b.insert(b.end(), cr.b.begin(), cr.b.end());
        if (solve_lp(c, A, b, th) == DAQP_EXIT_OPTIMAL) return dot(c.data(), th.data(), nth);
        // The set is empty, or the LP failed numerically => bisection, where lo is only raised if {th : c'th <= t} is proven
        // to not intersect the set
        th.clear();
        std::copy(A.v.begin(), A.v.end(), ws.A.col(0));
        std::copy(b.begin(), b.end(), ws.b.begin());
        if (!ws.is_nonempty(A.c)) return INFINITY;
        const double nc = norm2(c.data(), nth);
        double hi = 0;
        for (int l = 0; l < nth; l++) { ws.A(l, A.c) = c[l] / nc; hi += std::fabs(c[l]) / nc; } // (|th_l| <= 1)
        for (double lo = -hi;;) {
            const double t = 0.5 * (lo + hi);
            if (hi - lo < 1e-10) return nc * lo;
            ws.b[A.c] = t;
            if (!ws.is_nonempty(A.c + 1)) { lo = t; continue; }
            hi = t;
            const double *p = ws.point();
            bool inside = true;
            for (int i = 0; i < A.c && inside; i++) inside = dot(A.col(i), p, nth) <= b[i] + 1e-8; // (false if NaN)
            if (inside) th.assign(p, p + nth);
        }
    }
    // Radius of the largest ball in the intersection of the cell and region r (NaN if the LP failed)
    double radius(const Mat &A, const Vec &b, int r, Vec *center = nullptr) const {
        Vec x;
        const double radius = largest_ball({{&A, &b, A.c}, {&CRs[r].A, &CRs[r].b, CRs[r].A.c}}, x);
        if (center) *center = x;
        return radius;
    }

    struct Max { double val = -INFINITY; Vec th; };
    // Maximize min_j D[j]'[th;1] over the intersection of the cell and region r, with the simplex method for the dual in
    // extended precision, since the tolerances of the LPs in DAQP are multiplied by the gains of the laws, which can be large
    // (and the intersection can be thin). The value is -infinity if the intersection is empty. The value in all iterations is an
    // upper bound (since the dual variables are nonnegative) => out always contains a valid bound
    void maxmin_simplex(const std::vector<Vec> &D, const Node &node, int r, Max &out) const {
        const Region &cr = CRs[r];
        const double tol = 1e-22;
        const int n = nth + 1;
        std::vector<Quad> G, h; // maximize y(end) subject to G'y <= h. The first columns, -1 <= th <= 1, give an initial basis
        auto add = [&](const double *a, double sgn, double last, double b, double s) {
            for (int l = 0; l < nth; l++) G.push_back(Quad(sgn * a[l]) / s);
            G.push_back(Quad(last) / s); h.push_back(Quad(b) / s);
        };
        Vec e(nth, 0.0);
        for (double sgn : {1.0, -1.0}) for (int l = 0; l < nth; l++) { e[l] = 1; add(e.data(), sgn, 0, 1, 1); e[l] = 0; }
        for (int i = 0; i < node.A.c; i++) add(node.A.col(i), 1, 0, node.b[i], 1);
        for (int i = 0; i < cr.A.c; i++) add(cr.A.col(i), 1, 0, cr.b[i], 1);
        for (const Vec &d : D) add(d.data(), -1, 1, d[nth], std::sqrt(1 + dot(d.data(), d.data(), nth)));
        const int m = int(h.size());
        std::vector<int> basis;
        for (int l = 0; l < nth; l++) basis.push_back(D[0][l] >= 0 ? l : nth + l);
        basis.push_back(m - int(D.size()));
        std::vector<Quad> B(size_t(n) * n), y(n), lam(n), d(n);
        for (int iter = 0; iter < 1000; iter++) {
            for (int i = 0; i < n; i++) {
                for (int l = 0; l < n; l++) B[size_t(l) * n + i] = G[size_t(basis[i]) * n + l]; // (transposed)
                y[i] = h[basis[i]];
            }
            if (!solve(B, n, {&y})) return;
            const bool bland = iter > 200; // (=> no cycling)
            int enter = -1;
            double violation = tol;
            for (int j = 0; j < m && !(bland && enter >= 0); j++) {
                Quad v = -h[j];
                for (int l = 0; l < n; l++) v = v + G[size_t(j) * n + l] * y[l];
                if (v.hi > violation) { enter = j; violation = v.hi; }
            }
            if (y[nth].hi < out.val) {
                out.val = y[nth].hi;
                out.th.resize(nth);
                for (int l = 0; l < nth; l++) out.th[l] = y[l].hi;
            }
            if (enter < 0) return;
            for (int i = 0; i < n; i++) for (int l = 0; l < n; l++) B[size_t(i) * n + l] = G[size_t(basis[i]) * n + l];
            std::fill(lam.begin(), lam.end(), Quad());
            lam[nth] = 1;
            for (int l = 0; l < n; l++) d[l] = G[size_t(enter) * n + l];
            if (!solve(B, n, {&lam, &d})) return;
            // Select the largest pivot among those that keep lam >= -1e-18 (=> the basis is not almost singular if there are
            // almost parallel constraints)
            double step = INFINITY;
            auto ratio = [&](int i, double slack) { return (std::max(lam[i].hi, 0.0) + slack) / d[i].hi; };
            for (int i = 0; i < n; i++) if (d[i].hi > tol) step = std::min(step, ratio(i, 1e-18));
            int leave = -1;
            for (int i = 0; i < n; i++)
                if (d[i].hi > tol && ratio(i, 0) <= step && (leave < 0 || (bland ? basis[i] < basis[leave] : d[i].hi > d[leave].hi)))
                    leave = i;
            if (leave < 0) { out = {}; return; } // the dual is unbounded => the set is empty
            basis[leave] = enter;
        }
    }
    // xs <- A\xs for the n x n matrix A, which is stored by columns and is overwritten. Returns false if A is singular
    static bool solve(std::vector<Quad> &A, int n, const std::vector<std::vector<Quad> *> &xs) {
        auto a = [&](int i, int j) -> Quad & { return A[size_t(j) * n + i]; };
        for (int k = 0; k < n; k++) {
            int piv = k;
            for (int i = k + 1; i < n; i++) if (std::fabs(a(i, k).hi) > std::fabs(a(piv, k).hi)) piv = i;
            if (!(std::fabs(a(piv, k).hi) > 1e-24)) return false;
            if (piv != k) {
                for (int j = k; j < n; j++) std::swap(a(k, j), a(piv, j));
                for (auto *x : xs) std::swap((*x)[k], (*x)[piv]);
            }
            for (int i = k + 1; i < n; i++) {
                if (a(i, k).hi == 0) continue;
                const Quad l = -(a(i, k) / a(k, k));
                for (int j = k + 1; j < n; j++) a(i, j) = a(i, j) + l * a(k, j);
                for (auto *x : xs) (*x)[i] = (*x)[i] + l * (*x)[k];
            }
        }
        for (auto *x : xs)
            for (int i = n - 1; i >= 0; i--) {
                for (int j = i + 1; j < n; j++) (*x)[i] = (*x)[i] - a(i, j) * (*x)[j];
                (*x)[i] = (*x)[i] / a(i, i);
            }
        return true;
    }
    // Upper bound on the maximum of min_j D[j]'[th;1] over the intersection of the cell and region r, and a point where this
    // is attained (-infinity if the intersection is empty). It can be conservative if it exceeds tol, unless exact is true
    Max maxmin(FeasWorkspace &ws, const std::vector<Vec> &D, const Node &node, int r, bool exact = true) const {
        const Region &cr = CRs[r];
        Max m;
        m.val = INFINITY;
        for (const Vec &d : D) {
            double ub = d[nth]; // (|th_l| <= 1)
            for (int l = 0; l < nth; l++) ub += std::fabs(d[l]);
            m.val = std::min(m.val, ub);
        }
        if (m.val <= tol) return m;
        // Maximize v subject to v <= D[j]'[th;1] (where each constraint is normalized)
        Mat A(nth + 1, 0);
        Vec b, col(nth + 1), c(nth + 1, 0.0), x;
        auto add = [&](const Mat &X, const Vec &bx) {
            for (int i = 0; i < X.c; i++) {
                std::copy_n(X.col(i), nth, col.begin()); col[nth] = 0;
                A.append_col(col.data()); b.push_back(bx[i]);
            }
        };
        add(node.A, node.b); add(cr.A, cr.b);
        for (const Vec &d : D) {
            const double s = std::sqrt(1 + dot(d.data(), d.data(), nth));
            for (int l = 0; l < nth; l++) col[l] = -d[l] / s;
            col[nth] = 1 / s;
            A.append_col(col.data()); b.push_back(d[nth] / s);
        }
        c[nth] = -1;
        if (solve_lp(c, A, b, x) == DAQP_EXIT_OPTIMAL && x[nth] <= tol) return {x[nth], Vec(x.begin(), x.end() - 1)};
        if (!exact) return m;
        std::copy(node.A.v.begin(), node.A.v.end(), ws.A.col(0));
        std::copy(node.b.begin(), node.b.end(), ws.b.begin());
        std::copy(cr.A.v.begin(), cr.A.v.end(), ws.A.col(node.A.c));
        std::copy(cr.b.begin(), cr.b.end(), ws.b.begin() + node.A.c);
        if (!ws.is_nonempty(node.A.c + cr.A.c)) return {};
        maxmin_simplex(D, node, r, m);
        return m;
    }

    // As check_leaf, but for lattice expressions. With f = max_t min_{j in t} f_j (min-max is handled by changing signs):
    //  - f-g is maximized with one LP for each term
    //  - g-f = min_t max_{j in t} (g-f_j) is maximized by selecting one j from each term, with branch and bound
    void check_lattice_leaf(const Node &node, FeasWorkspace &ws, Result &res) const {
        const int id = node.id - N;
        res.n_leaves++;
        res.n_pairs += (long long)(node.regs.size()) * nz;
        for (int r : node.regs) {
            double rad = -1; // (computed if it is needed)
            for (int k = 0; k < nz; k++) {
                const Lattice &l = tree.leaves[id][k];
                const double sgn = l.is_minmax ? -1 : 1, *g = CRs[r].z.col(k);
                double lo = lims(k, 0), hi = lims(k, 1);
                if (l.is_minmax) { std::swap(lo, hi); lo = -lo; hi = -hi; }
                const std::vector<int> ids = l.laws();
                std::map<int, Vec> D, Dneg; // f_j-g and g-f_j
                for (int j : ids) {
                    Vec d(nth + 1), dneg(nth + 1);
                    const double *f = fbs.col(j * nz + k);
                    for (int i = 0; i <= nth; i++) { d[i] = sgn * (f[i] - g[i]); dneg[i] = -d[i]; }
                    D[j] = d; Dneg[j] = dneg;
                }
                // (as in check_leaf, f-g <= min(f-g, hi-g) and g-f <= min(g-f, g-lo) with clipping)
                std::vector<Vec> upper, lower;
                Vec gs(nth + 1), gsneg(nth + 1);
                for (int i = 0; i <= nth; i++) { gs[i] = sgn * g[i]; gsneg[i] = -gs[i]; }
                if (!std::isinf(hi)) { gsneg[nth] += hi; upper.push_back(gsneg); }
                if (!std::isinf(lo)) { gs[nth] -= lo; lower.push_back(gs); }
                Max e;
                e.val = 0;
                auto update = [&](const Max &m) { if (m.val > e.val) e = m; };
                for (const auto &t : l.terms) {
                    std::vector<Vec> X = upper;
                    for (int j : t) X.push_back(D[j]);
                    update(maxmin(ws, X, node, r));
                }
                // Laws that are never below g do not have to be considered in the selection (they give an error <= tol)
                auto selection = [&](const std::vector<int> &S, bool exact) {
                    std::vector<Vec> X;
                    for (int j : S) X.push_back(Dneg[j]);
                    X.insert(X.end(), lower.begin(), lower.end());
                    return maxmin(ws, X, node, r, exact);
                };
                std::map<int, Max> bounds;
                for (int j : ids) bounds[j] = selection({j}, false);
                std::vector<std::vector<int>> terms;
                bool covered = false;
                for (const auto &t : l.terms) {
                    std::vector<int> x;
                    for (int j : t) if (bounds[j].val > tol) x.push_back(j);
                    if (x.empty() && !covered) { // (g-f <= the largest error in this term)
                        covered = true;
                        for (int j : t) update(bounds[j]);
                    }
                    terms.push_back(x);
                }
                if (!covered) {
                    for (const auto &m : bounds) if (m.second.val <= tol) update(m.second);
                    std::stable_sort(terms.begin(), terms.end(), [](const auto &a, const auto &b) { return a.size() < b.size(); });
                    std::vector<int> S; // the laws that are selected in the first terms
                    std::function<void(size_t)> search = [&](size_t q) {
                        if (q == terms.size()) { update(selection(S, true)); return; }
                        for (int j : terms[q]) if (std::find(S.begin(), S.end(), j) != S.end()) { search(q + 1); return; } // (no new constraint)
                        for (int j : terms[q]) {
                            S.push_back(j);
                            const Max m = selection(S, false);
                            if (m.val <= tol) update(m);
                            else search(q + 1);
                            S.pop_back();
                        }
                    };
                    search(0);
                }
                if (e.val <= res.max_error) continue;
                if (e.val > tol) { // Ignore slivers
                    if (rad == -1) rad = radius(node.A, node.b, r);
                    if (rad < eps) continue;
                }
                res.max_error = e.val;
                res.leaf = id; res.region = r; res.output = k;
                res.th = e.th; res.A = node.A; res.b = node.b;
            }
        }
    }

    // Update the largest error with the errors in a leaf
    void check_leaf(const Node &node, FeasWorkspace &ws, Result &res) const {
        const int fid = node.id - N;
        if (!tree.leaves.empty()) { check_lattice_leaf(node, ws, res); return; }
        res.n_leaves++;
        res.n_pairs += (long long)(node.regs.size()) * nz;
        Vec c(nth), lo(nth + 1, 0.0), up(nth + 1, 0.0);
        for (int r : node.regs)
            for (int k = 0; k < nz; k++) {
                const double *f = fbs.col(fid * nz + k), *g = CRs[r].z.col(k);
                if (std::equal(f, f + nth + 1, g)) continue;
                lo[nth] = lims(k, 0); up[nth] = lims(k, 1);
                // Upper bound on (p-q)'[th;1] over the intersection of the cell and the region
                auto maximize = [&](const double *p, const double *q) {
                    if (std::isinf(p[nth] - q[nth])) return Max{p[nth] - q[nth], {}}; // (no limit)
                    double slope = 0;
                    for (int l = 0; l < nth; l++) { c[l] = q[l] - p[l]; slope += std::fabs(c[l]); }
                    const double ub = slope + p[nth] - q[nth]; // (|th_l| <= 1)
                    if (ub <= tol || slope < 1e-12) return Max{ub, {}};
                    Max m;
                    m.val = p[nth] - q[nth] - minimize(ws, c, node, r, m.th);
                    return m;
                };
                auto min = [](Max a, Max b) { return b.val < a.val ? b : a; };
                // With clipping, f and g are clipped to [lo,up] (the law of a small region can be inexact, and exceed the
                // limits). Then f-g <= min(f-g, up-g) and g-f <= min(g-f, g-lo), if these are positive
                Max e = maximize(f, g), below = maximize(g, f);
                if (e.val > tol) e = min(e, maximize(up.data(), g));
                if (below.val > tol) below = min(below, maximize(g, lo.data()));
                if (below.val > e.val) e = below;
                if (e.val <= res.max_error) continue;
                // The intersection test can be inconclusive => make sure that errors are not from ignored slivers
                if (e.val > tol && radius(node.A, node.b, r) < eps) continue;
                res.max_error = e.val;
                res.leaf = fid; res.region = r; res.output = k;
                res.th = e.th; res.A = node.A; res.b = node.b;
            }
    }
};
} // namespace

void certify_tree(const pdaqp_tree &tree, const pdaqp_solution &sol, double eps, double tol, int nt, pdaqp_certificate &cert, double *th, double *center) {
    cert = {0.0, 1, 0, 0, -1, -1, -1, 0.0};
    if (sol.regions.empty()) return;
    const Certifier c(tree, sol, eps, tol);
    int max_len = 0;
    for (const Region &cr : c.CRs) max_len = std::max(max_len, cr.A.c);
    std::vector<std::unique_ptr<FeasWorkspace>> wss;
    for (int k = 0; k < nt; k++) {
        wss.push_back(std::make_unique<FeasWorkspace>(c.nth, tree.depth + max_len + 3, c.nth / 2.0));
        set_tree_tolerances(*wss.back());
    }
    Node root{0, Mat(c.nth, 0), {}, std::vector<int>(c.CRs.size())};
    std::iota(root.regs.begin(), root.regs.end(), 0);
    if (tree.mirror_id >= 0) {
        Vec a(c.nth, 0.0);
        a[tree.mirror_id] = -1;
        root.A.append_col(a.data());
        root.b.push_back(0.0);
    }
    // Split the first levels of the tree into subtrees that are certified in parallel
    std::vector<Node> nodes;
    nodes.push_back(std::move(root));
    while (nt > 1 && nodes.size() < size_t(8 * nt) && std::any_of(nodes.begin(), nodes.end(), [&](const Node &n) { return n.id < c.N; })) {
        std::vector<Node> next;
        for (Node &n : nodes) {
            if (n.id < c.N) c.split(std::move(n), *wss[0], next);
            else next.push_back(std::move(n));
        }
        nodes = std::move(next);
    }
    std::vector<Result> results(nodes.size());
    std::atomic<size_t> next{0};
    run_threads(nt, [&](int k) {
        for (size_t i; (i = next++) < nodes.size();) {
            std::vector<Node> stack;
            stack.push_back(std::move(nodes[i]));
            while (!stack.empty()) {
                Node node = std::move(stack.back());
                stack.pop_back();
                if (node.id >= c.N) c.check_leaf(node, *wss[k], results[i]);
                else c.split(std::move(node), *wss[k], stack);
            }
        }
    });
    const Result *worst = &results[0];
    for (const Result &r : results) {
        cert.n_leaves += r.n_leaves; cert.n_pairs += r.n_pairs;
        if (r.max_error > worst->max_error) worst = &r;
    }
    cert.max_error = worst->max_error;
    cert.certified = cert.max_error <= tol;
    if (worst->leaf < 0) return;
    const int n = int(sol.regions.size());
    cert.leaf = worst->leaf; cert.output = worst->output; cert.region = worst->region % n;
    Vec x;
    cert.radius = c.radius(worst->A, worst->b, worst->region, &x);
    const Vec &x_max = worst->th.empty() ? x : worst->th;
    const double s = worst->region >= n ? -1 : 1; // (mirrored region)
    for (int l = 0; l < c.nth; l++) {
        if (th) th[l] = s * x_max[l] / sol.scaling[l] + sol.center[l];
        if (center) center[l] = s * x[l] / sol.scaling[l] + sol.center[l];
    }
}
} // namespace pdaqp
