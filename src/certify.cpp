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

    // min c'th over the intersection of the cell and region r (infinite if this is empty)
    double minimize(const Vec &c, const Mat &A, const Vec &b, int r, Vec &th) const {
        Mat Ar = A;
        Vec br = b;
        Ar.v.insert(Ar.v.end(), CRs[r].A.v.begin(), CRs[r].A.v.end());
        Ar.c += CRs[r].A.c;
        br.insert(br.end(), CRs[r].b.begin(), CRs[r].b.end());
        if (solve_lp(c, Ar, br, th) != DAQP_EXIT_OPTIMAL) return INFINITY;
        return dot(c.data(), th.data(), nth);
    }
    // Radius of the largest ball in the intersection of the cell and region r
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
        return solved ? x[nth] : -INFINITY;
    }

    // Update the largest error with the errors in a leaf
    void check_leaf(const Node &node, Result &res) const {
        const int fid = node.id - N;
        res.n_leaves++;
        res.n_pairs += (long long)(node.regs.size()) * nz;
        Vec c(nth), th, th2;
        for (int r : node.regs)
            for (int k = 0; k < nz; k++) {
                const double *f = fbs.col(fid * nz + k), *g = CRs[r].z.col(k);
                double slope = 0, diff = 0, err = 0;
                for (int l = 0; l < nth; l++) slope += std::fabs(g[l]);
                // (the feedback in a small region can be inexact => deviations from the limits are included in the error)
                const double dev_l = slope + std::fabs(lims(k, 0) - g[nth]), dev_u = slope + std::fabs(lims(k, 1) - g[nth]);
                if (dev_u <= tol) { // saturated at the upper limit: does f'[th;1] reach the limit?
                    for (int l = 0; l < nth; l++) c[l] = f[l];
                    err = std::max(0.0, lims(k, 1) - (minimize(c, node.A, node.b, r, th) + f[nth])) + dev_u;
                } else if (dev_l <= tol) {
                    for (int l = 0; l < nth; l++) c[l] = -f[l];
                    err = std::max(0.0, -minimize(c, node.A, node.b, r, th) + f[nth] - lims(k, 0)) + dev_l;
                } else {
                    for (int l = 0; l <= nth; l++) diff = std::max(diff, std::fabs(f[l] - g[l]));
                    if (diff == 0) continue;
                    for (int l = 0; l < nth; l++) c[l] = g[l] - f[l];
                    const double emax = -minimize(c, node.A, node.b, r, th) + f[nth] - g[nth];
                    for (double &x : c) x = -x;
                    const double emin = minimize(c, node.A, node.b, r, th2) + f[nth] - g[nth];
                    if (std::isinf(emax) || std::isinf(emin)) continue; // empty intersection
                    err = std::max(std::max(emax, -emin), 0.0);
                    if (-emin > emax) th = th2;
                }
                if (std::isinf(err) || err <= res.max_error) continue;
                // The intersection test can be inconclusive => make sure that errors are not from ignored slivers
                if (err > tol && radius(node.A, node.b, r) < eps) continue;
                res.max_error = err;
                res.leaf = fid; res.region = r; res.output = k;
                res.th = th; res.A = node.A; res.b = node.b;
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
                if (node.id >= c.N) c.check_leaf(node, results[i]);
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
    const double s = worst->region >= n ? -1 : 1; // (mirrored region)
    for (int l = 0; l < c.nth; l++) {
        if (th) th[l] = s * worst->th[l] / sol.scaling[l] + sol.center[l];
        if (center) center[l] = s * x[l] / sol.scaling[l] + sol.center[l];
    }
}
} // namespace pdaqp
