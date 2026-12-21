// Certification of binary search trees (port of treecert.jl). The tree is traversed while keeping track of the regions
// that intersect the cell of each node. In the leaves, the error is maximized over the intersection of the cell and each
// region by solving LPs.
#include "internal.hpp"
#include <atomic>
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
        Mat Ar(nth + 1, 0);
        Vec br = b, col(nth + 1), obj(nth + 1, 0.0), x;
        for (const Mat *X : {&A, &CRs[r].A})
            for (int i = 0; i < X->c; i++) { std::copy_n(X->col(i), nth, col.begin()); col[nth] = 1; Ar.append_col(col.data()); }
        std::fill(col.begin(), col.end(), 0.0);
        col[nth] = 1; obj[nth] = -1;
        Ar.append_col(col.data());
        br.insert(br.end(), CRs[r].b.begin(), CRs[r].b.end());
        br.push_back(1.0);
        const bool solved = solve_lp(obj, Ar, br, x) == DAQP_EXIT_OPTIMAL;
        if (center) center->assign(x.begin(), x.end());
        return solved ? x[nth] : NAN;
    }

    // Update the largest error with the errors in a leaf
    void check_leaf(const Node &node, FeasWorkspace &ws, Result &res) const {
        const int fid = node.id - N;
        res.n_leaves++;
        res.n_pairs += (long long)(node.regs.size()) * nz;
        Vec c(nth), lo(nth + 1, 0.0), up(nth + 1, 0.0);
        struct Max { double val; Vec th; };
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
