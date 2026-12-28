// Binary search trees for explicit solutions (port of build_tree in ParametricDAQP.jl)
#include "internal.hpp"
#include <atomic>
#include <climits>
#include <condition_variable>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <unordered_map>

namespace pdaqp {
namespace {

constexpr double EPS_GAP = 1e-8 + 1e-12;
constexpr int EMPTY_LEAF = -2; // Leaf without regions, which is removed when the tree is folded

struct Facet { int hp; signed char sign; }; // a'th <= b (1) or a'th >= b (-1) in the region
struct Branch { int hp; int sign; };
bool operator==(const Branch &a, const Branch &b) { return a.hp == b.hp && a.sign == b.sign; }
using Facets = std::vector<Facet>; // sorted by hp

struct Worker {
    FeasWorkspace ws;
    std::vector<int> fb_stamp, law_stamp, hp_stamp, hp_neg, hp_pos;
    std::vector<char> hp_several;
    int stamp = 0, hstamp = 0;
    Worker(int nth, int nc_max) : ws(nth, nc_max, nth / 2.0) { set_tree_tolerances(ws); }
};

// Points in regions, where pos[k] is the index of the point in the k:th region in a list of regions (-1 if there is none)
struct Witnesses {
    std::vector<int> pos;
    Vec pts;
    const double *get(size_t k, int nth) const { return pos.empty() || pos[k] < 0 ? nullptr : &pts[size_t(pos[k]) * nth]; }
};
struct Node {
    int id;
    std::vector<int> regs; // sorted
    std::vector<Branch> branches;
    Witnesses wits;
};
struct Split {
    int hp = -1;
    std::vector<int> regs[2]; // regions with points above/below the halfplane
    Witnesses wits[2];
    int leaf[2] = {-1, -1};   // feedback that can be used in all of the regions (-1 if there is none)
    std::unique_ptr<LatticeBuilder::Candidate> lattice[2]; // lattice expressions that can be used in all of the regions
};

bool is_inside(const double *p, const FeasWorkspace &ws, int m, double tol) { // (the first halfplane is ignored)
    for (int k = 1; k < m; k++) if (!(dot(ws.A.col(k), p, ws.A.r) <= ws.b[k] + tol)) return false;
    return true;
}

struct Builder {
    const std::vector<Region> &CRs;
    const pdaqp_tree_options &o;
    const int nth, nz, nR;
    bool clipping;
    double max_error = 0;
    Mat lims;
    Mat hps; // (nth+1) x nh
    std::vector<Facets> reg2hp;
    std::vector<int> fb_ids, fb_reps, prim_ids; // fb_reps: region that represents each feedback
    int nfb = 0, nh = 0;
    std::vector<std::unique_ptr<Worker>> workers;
    // Classification of the full regions: bit i of row h is set if region i has points above/below halfplane h
    size_t words = 0;
    std::vector<uint64_t> above, below;
    // Tree: child[i] is the first of the two children (-1 for leaves, where hp_list is the feedback)
    std::vector<int> hp_list, child;
    int depth = 0;
    // Lattice expressions (NULL if these are not used). Leaves >= nfb in hp_list are lattice_leaves[leaf-nfb]
    std::unique_ptr<LatticeBuilder> lattice;
    std::vector<double> region_weights;
    int n_free_laws = 0;        // number of laws that are not saturated
    std::vector<Leaf> lattice_leaves;
    std::map<Leaf, int> lattice_ids;
    std::vector<Mat> new_laws;  // feedbacks nfb, nfb+1, ... (that are missing in the solution)
    std::map<Vec, int> new_law_ids;

    Builder(const std::vector<Region> &CRs, const pdaqp_tree_options &o, bool clipping, const Mat &lims)
        : CRs(CRs), o(o), nth(CRs[0].A.r), nz(CRs[0].z.c), nR(int(CRs.size())), clipping(clipping), lims(lims) {}

    // ----------------------------------- Halfplanes and feedbacks ----------------------------------------
    // Unique halfplanes that are facets of the regions ([a;b] equal up to sign and tol). Candidates are found by
    // sorting on |sum([a;b])|, which differs by at most dim*tol for equal halfplanes.
    void find_halfplanes() {
        const double tol = o.hp_tol;
        const int dim = nth + 1;
        Vec facets;
        std::vector<int> facet2reg;
        for (int r = 0; r < nR; r++)
            for (int i = 0; i < CRs[r].A.c; i++) {
                const double *a = CRs[r].A.col(i), b = CRs[r].b[i];
                const int nnz = int(std::count_if(a, a + nth, [&](double x) { return std::fabs(x) > tol; }));
                if (nnz == 0 || (nnz == 1 && std::fabs(b - 1) <= tol)) continue; // (bounds on th are not needed)
                facets.insert(facets.end(), a, a + nth);
                facets.push_back(b);
                facet2reg.push_back(r);
            }
        const int nf = int(facet2reg.size());
        Vec key(nf);
        for (int i = 0; i < nf; i++)
            key[i] = std::fabs(std::accumulate(&facets[size_t(i) * dim], &facets[size_t(i) * dim] + dim, 0.0));
        std::vector<int> order(nf), rep(nf), active;
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return key[a] < key[b]; });
        for (int i : order) {
            active.erase(std::remove_if(active.begin(), active.end(),
                        [&](int r) { return !(key[i] - key[r] <= dim * tol); }), active.end());
            const double *f = &facets[size_t(i) * dim];
            rep[i] = i;
            for (int r : active) {
                const double *g = &facets[size_t(r) * dim];
                bool same = true, opposite = true;
                for (int l = 0; l < dim && (same || opposite); l++) {
                    same &= std::fabs(f[l] - g[l]) <= tol;
                    opposite &= std::fabs(f[l] + g[l]) <= tol;
                }
                if (same || opposite) { rep[i] = r; break; }
            }
            if (rep[i] == i) active.push_back(i);
        }
        // Number the halfplanes in order of first appearance
        std::vector<int> ids(nf, -1);
        hps = Mat(dim, 0);
        reg2hp.assign(nR, {});
        Vec h(dim);
        for (int i = 0; i < nf; i++) {
            const double *f = &facets[size_t(i) * dim];
            int &id = ids[rep[i]];
            if (id < 0) {
                int l = 0;
                while (!(std::fabs(f[l]) > tol)) l++;
                for (int k = 0; k < dim; k++) h[k] = f[l] > 0 ? f[k] : -f[k];
                id = hps.c;
                hps.append_col(h.data());
            }
            const signed char sign = dot(f, hps.col(id), nth) > 0 ? 1 : -1;
            Facets &fs = reg2hp[facet2reg[i]];
            auto it = std::find_if(fs.begin(), fs.end(), [&](const Facet &x) { return x.hp == id; });
            if (it == fs.end()) fs.push_back({id, sign});
            else it->sign = sign;
        }
    }

    // Two feedbacks are the same if the difference is at most tol (with transitivity). Candidates are found by
    // sorting on sum(z).
    void find_feedbacks() {
        const size_t len = CRs[0].z.v.size();
        const double tol = o.fb_tol, window = double(len) * tol;
        Vec s(nR);
        for (int i = 0; i < nR; i++) s[i] = std::accumulate(CRs[i].z.v.begin(), CRs[i].z.v.end(), 0.0);
        std::vector<int> order(nR), parent(nR);
        std::iota(order.begin(), order.end(), 0);
        std::iota(parent.begin(), parent.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return s[a] < s[b]; });
        auto find = [&](int i) { while (parent[i] != i) i = parent[i] = parent[parent[i]]; return i; };
        for (int k = 0; k < nR; k++) {
            const int i = order[k];
            for (int l = k - 1; l >= 0; l--) {
                const int j = order[l];
                if (s[i] - s[j] > window) break;
                const int ri = find(i), rj = find(j);
                if (ri == rj) continue;
                bool same = true;
                for (size_t q = 0; same && q < len; q++) same = std::fabs(CRs[i].z.v[q] - CRs[j].z.v[q]) <= tol;
                if (same) parent[ri] = rj;
            }
        }
        std::vector<int> root2id(nR, -1);
        fb_ids.resize(nR);
        for (int i = 0; i < nR; i++) {
            int &id = root2id[find(i)];
            if (id < 0) { id = nfb++; fb_reps.push_back(i); }
            fb_ids[i] = id;
        }
    }
    const Mat &feedback(int f) const { return CRs[fb_reps[f]].z; }

    // Pairs of feedbacks on different sides of the halfplanes that are used in the tree
    std::vector<std::vector<std::pair<int, int>>> neighboring_feedbacks() const {
        std::vector<std::vector<int>> sides[2] = {std::vector<std::vector<int>>(nh), std::vector<std::vector<int>>(nh)};
        for (int i = 0; i < nR; i++) for (const Facet &f : reg2hp[i]) sides[f.sign == 1 ? 0 : 1][f.hp].push_back(fb_ids[i]);
        std::vector<std::vector<std::pair<int, int>>> pairs(nh);
        for (int h = 0; h < nh; h++) {
            for (auto &side : sides) {
                std::sort(side[h].begin(), side[h].end());
                side[h].erase(std::unique(side[h].begin(), side[h].end()), side[h].end());
            }
            for (int f : sides[0][h]) for (int g : sides[1][h]) if (f != g) pairs[h].push_back({f, g});
        }
        return pairs;
    }
    // For halfplane a'th <= b, find laws (i,j) such that a'th <= b <=> law_i'[th;1] <= law_j'[th;1]. Possible since the
    // solution is continuous. The laws are numbered as in pdaqp_tree_data (nf: number of feedbacks in the tree, fb_map: maps
    // to these, or -1). Pairs with nearly equal laws are sensitive to rounding: the hyperplane is moved by, approximately,
    // amp*eps when the laws are stored with precision eps. The least sensitive pair is selected. (nz: number of outputs)
    // law_map[f*nz+k] is the law for output k of feedback f in the tree (-1 if it is not used in the tree)
    void find_laws(int h, const std::vector<std::pair<int, int>> &neighbors, const std::vector<int> &law_map, int nf, int nz,
                   int laws[2], double &amp) const {
        const double tol = 1e-8;
        laws[0] = laws[1] = -1;
        amp = INFINITY;
        auto law = [&](int f, int k, Vec &x) { // returns the id (-1 if the law is not in the tree)
            const double *z = feedback(f).col(k);
            x.assign(z, z + nth + 1);
            const int id = law_map[size_t(f) * nz + k];
            if (id >= 0 && lattice) x.assign(tree_laws.col(id), tree_laws.col(id) + nth + 1); // (might be from another feedback)
            if (id >= 0) return id;
            if (!clipping) return -1;
            for (int l = 0; l < nth; l++) if (std::fabs(z[l]) > tol) return -1;
            for (int side = 0; side < 2; side++)
                if (std::fabs(z[nth] - lims(k, side)) <= tol) {
                    std::fill(x.begin(), x.end(), 0.0);
                    x[nth] = lims(k, side);
                    return (nf + side) * nz + k;
                }
            return -1;
        };
        Vec li, lj;
        for (const auto &fg : neighbors)
            for (int k = 0; k < nz; k++) {
                const int i = law(fg.first, k, li), j = law(fg.second, k, lj);
                if (i >= 0 && j >= 0) try_laws(h, i, li.data(), j, lj.data(), tol, laws, amp);
            }
    }
    // Use the laws i and j for halfplane h if they are less sensitive than the current ones
    void try_laws(int h, int i, const double *li, int j, const double *lj, double tol, int laws[2], double &amp) const {
        const double *a = hps.col(h), b = a[nth];
        double s = 0, err = 0, size = 0;
        for (int l = 0; l < nth; l++) s += (li[l] - lj[l]) * a[l];
        s /= dot(a, a, nth);
        if (std::fabs(s) < 1e-12) return;
        for (int l = 0; l < nth; l++) err += std::fabs(li[l] - lj[l] - s * a[l]);
        err += std::fabs(li[nth] - lj[nth] + s * b);
        for (int l = 0; l <= nth; l++) size += std::fabs(li[l]) + std::fabs(lj[l]);
        if (err / std::fabs(s) > tol || size / std::fabs(s) >= amp) return;
        amp = size / std::fabs(s);
        laws[0] = s > 0 ? i : j; laws[1] = s > 0 ? j : i;
    }
    // As find_laws, but consider all pairs of laws for the same output in the tree (ids[k], including limits), where L
    // contains the laws. The laws in a pair are equal after being projected on the complement of [a;-b] => only consider
    // laws with almost the same value of a random linear function of the projection
    void find_laws_in_tree(int h, const std::vector<std::vector<int>> &ids, const std::vector<Mat> &L, int laws[2], double &amp) const {
        Vec v(hps.col(h), hps.col(h) + nth + 1), r(nth + 1);
        v[nth] = -v[nth];
        for (int l = 0; l <= nth; l++) r[l] = std::sin(12.9898 * (l + 1)) + 0.1; // (deterministic)
        const double c = dot(r.data(), v.data(), nth + 1) / dot(v.data(), v.data(), nth + 1);
        for (int l = 0; l <= nth; l++) r[l] -= c * v[l];
        for (size_t k = 0; k < ids.size(); k++) {
            const int n = L[k].c;
            double max = 0;
            for (double x : L[k].v) max = std::max(max, std::fabs(x));
            std::vector<std::pair<double, int>> keys;
            for (int i = 0; i < n; i++) keys.push_back({dot(L[k].col(i), r.data(), nth + 1), i});
            std::sort(keys.begin(), keys.end());
            for (int p = 0; p < n; p++)
                for (int q = p + 1; q < n && keys[q].first - keys[p].first <= 1e-6 + 1e-8 * max; q++) {
                    const int i = keys[p].second, j = keys[q].second;
                    try_laws(h, ids[k][i], L[k].col(i), ids[k][j], L[k].col(j), 1e-8, laws, amp);
                }
        }
    }

    // Remove halfplanes that only have regions with the same feedback on both sides (halfplanes with regions on only
    // one side are kept, since they can be copies that were not recognized as such)
    void keep_separating_halfplanes() {
        std::vector<int> first(hps.c, -1), sides(hps.c, 0), new_id(hps.c, -1);
        std::vector<char> several(hps.c, 0);
        for (int i = 0; i < nR; i++)
            for (const Facet &f : reg2hp[i]) {
                if (first[f.hp] < 0) first[f.hp] = fb_ids[i];
                else if (first[f.hp] != fb_ids[i]) several[f.hp] = 1;
                sides[f.hp] |= f.sign == 1 ? 1 : 2;
            }
        Mat kept(nth + 1, 0);
        for (int h = 0; h < hps.c; h++) {
            if (!several[h] && sides[h] == 3) continue;
            new_id[h] = kept.c;
            kept.append_col(hps.col(h));
        }
        hps = std::move(kept);
        nh = hps.c;
        for (Facets &fs : reg2hp) {
            Facets kept_fs;
            for (const Facet &f : fs) if (new_id[f.hp] >= 0) kept_fs.push_back({new_id[f.hp], f.sign});
            std::sort(kept_fs.begin(), kept_fs.end(), [](const Facet &a, const Facet &b) { return a.hp < b.hp; });
            fs = std::move(kept_fs);
        }
    }

    // ------------------------------------------ Classification -------------------------------------------
    static bool bit(const std::vector<uint64_t> &x, size_t words, int h, int i) {
        return (x[size_t(h) * words + (i >> 6)] >> (i & 63)) & 1;
    }

    // Does region i have points above/below (with a margin) the halfplanes in hp_ids, within the branches?
    // Decided by an LP, unless it is known from the points th and w, or from the classification of the full region.
    // side[s][j] is set to 1 if so, and pts[s] (if given) to such points.
    void classify_region(FeasWorkspace &ws, int i, const std::vector<int> &hp_ids, int nbr, bool is_root,
                         const double *w, char *const side[2], double *const pts[2]) const {
        const Region &cr = CRs[i];
        const int m = 1 + nbr + cr.A.c;
        std::copy(cr.A.v.begin(), cr.A.v.end(), ws.A.col(1 + nbr));
        for (int k = 0; k < cr.A.c; k++) ws.b[1 + nbr + k] = cr.b[k] - EPS_GAP;
        const double *th = cr.th.data();
        const bool th_inside = is_root || is_inside(th, ws, m, 0.0);
        if (w && !is_inside(w, ws, m, 1e-10)) w = nullptr;
        auto facet = reg2hp[i].begin();
        for (size_t j = 0; j < hp_ids.size(); j++) { // (hp_ids is not always sorted)
            const int h = hp_ids[j];
            if (is_root) while (facet != reg2hp[i].end() && facet->hp < h) ++facet;
            else facet = std::lower_bound(reg2hp[i].begin(), reg2hp[i].end(), h,
                                          [](const Facet &f, int h) { return f.hp < h; });
            if (facet != reg2hp[i].end() && facet->hp == h) {
                side[facet->sign == 1][j] = 1;
                continue;
            }
            const double *a = hps.col(h), b = a[nth];
            const double slack = th_inside ? dot(a, th, nth) - b : 0.0, slack_w = w ? dot(a, w, nth) - b : 0.0;
            for (int s = 0; s < 2; s++) { // 0: above, 1: below
                if (!is_root && !lattice && !bit(s == 0 ? above : below, words, h, i)) continue; // (not exact with lattice)
                const double sgn = s == 0 ? 1 : -1;
                const double *pt = nullptr;
                if (sgn * slack >= EPS_GAP) pt = th;
                else if (sgn * slack_w >= EPS_GAP) pt = w;
                if (!pt) {
                    for (int l = 0; l < nth; l++) ws.A(l, 0) = -sgn * a[l];
                    ws.b[0] = -sgn * b - EPS_GAP;
                    if (!ws.is_nonempty(m)) continue;
                    pt = ws.point();
                }
                side[s][j] = 1;
                if (pts[s]) std::copy_n(pt, nth, pts[s] + j * nth);
            }
        }
    }

    // Approximate classification of region i, where it only is seen as being on both sides of a halfplane if this holds for
    // its extreme points along the axes. This does not require LPs for all pairs of regions and halfplanes
    void classify_extreme_points(int i, char *const side[2]) const {
        const Region &cr = CRs[i];
        std::vector<Vec> points{cr.th};
        Vec c(nth), x;
        for (int l = 0; l < nth; l++)
            for (double sgn : {1.0, -1.0}) {
                std::fill(c.begin(), c.end(), 0.0);
                c[l] = sgn;
                if (solve_lp(c, cr.A, cr.b, x) == DAQP_EXIT_OPTIMAL) points.push_back(x);
            }
        for (int h = 0; h < nh; h++)
            for (const Vec &p : points) {
                const double slack = dot(hps.col(h), p.data(), nth) - hps(nth, h);
                side[0][h] |= slack > 1e-7; side[1][h] |= slack < -1e-7;
            }
        for (const Facet &f : reg2hp[i]) { side[0][f.hp] = f.sign != 1; side[1][f.hp] = f.sign == 1; }
    }

    // Returns false if the callback stops the computations
    bool classify_full_regions() {
        words = (size_t(nR) + 63) / 64;
        above.assign(words * nh, 0); below.assign(words * nh, 0);
        std::vector<int> all(nh);
        std::iota(all.begin(), all.end(), 0);
        // Each thread takes blocks of 64 regions => no data races
        std::atomic<size_t> next{0};
        std::atomic<bool> interrupted{false};
        run_threads(int(workers.size()), [&](int k) {
            Callback callback(o.callback, o.callback_data);
            std::vector<char> s[2] = {std::vector<char>(nh), std::vector<char>(nh)};
            char *const side[2] = {s[0].data(), s[1].data()};
            double *const pts[2] = {nullptr, nullptr};
            std::vector<uint64_t> block[2] = {std::vector<uint64_t>(nh), std::vector<uint64_t>(nh)};
            for (size_t c; (c = next++) < words;) {
                for (auto &x : block) std::fill(x.begin(), x.end(), 0);
                for (int i = int(c * 64); i < std::min(nR, int((c + 1) * 64)); i++) {
                    if (k == 0 && callback.stop(PDAQP_PHASE_TREE, 0, nR - i)) interrupted = true;
                    if (interrupted) return;
                    for (auto &x : s) std::fill(x.begin(), x.end(), 0);
                    if (lattice) classify_extreme_points(i, side);
                    else classify_region(workers[k]->ws, i, all, 0, true, nullptr, side, pts);
                    for (int h = 0; h < nh; h++) {
                        block[0][h] |= uint64_t(s[0][h]) << (i & 63);
                        block[1][h] |= uint64_t(s[1][h]) << (i & 63);
                    }
                }
                for (int h = 0; h < nh; h++) { above[h * words + c] = block[0][h]; below[h * words + c] = block[1][h]; }
            }
        });
        return !interrupted;
    }

    // -------------------------------------------- Splitting ----------------------------------------------
    // Halfplanes that are facets of regions in the node, and that have regions with different feedbacks on the two
    // sides (all facets if there are no such halfplanes, which could happen due to numerics)
    std::vector<int> candidate_halfplanes(Worker &w, const Node &node) const {
        if (w.hp_stamp.empty()) {
            w.hp_stamp.assign(nh, 0); w.hp_neg.resize(nh); w.hp_pos.resize(nh); w.hp_several.resize(nh);
        }
        const int stamp = ++w.hstamp;
        std::vector<int> ids, sep;
        for (int i : node.regs)
            for (const Facet &f : reg2hp[i]) {
                if (w.hp_stamp[f.hp] != stamp) {
                    w.hp_stamp[f.hp] = stamp;
                    w.hp_neg[f.hp] = w.hp_pos[f.hp] = -1; w.hp_several[f.hp] = 0;
                    ids.push_back(f.hp);
                }
                int &first = f.sign == 1 ? w.hp_pos[f.hp] : w.hp_neg[f.hp];
                if (first < 0) first = fb_ids[i];
                else if (first != fb_ids[i]) w.hp_several[f.hp] = 1;
            }
        ids.erase(std::remove_if(ids.begin(), ids.end(), [&](int h) {
            return std::any_of(node.branches.begin(), node.branches.end(), [&](const Branch &b) { return b.hp == h; });
        }), ids.end());
        std::sort(ids.begin(), ids.end());
        for (int h : ids)
            if (w.hp_neg[h] >= 0 && w.hp_pos[h] >= 0 && (w.hp_neg[h] != w.hp_pos[h] || w.hp_several[h])) sep.push_back(h);
        return sep.empty() ? ids : sep;
    }

    // Number of regions in regs for which member(k) is true, and the number of different ids (ids < 0 are not counted)
    template <class Member>
    static void count(Worker &w, const std::vector<int> &regs, const std::vector<int> &ids, Member member, int &n, int &nu) {
        const int stamp = ++w.stamp;
        n = nu = 0;
        for (size_t k = 0; k < regs.size(); k++) {
            if (!member(k)) continue;
            n++;
            const int id = ids[regs[k]];
            if (id >= 0 && w.fb_stamp[id] != stamp) { w.fb_stamp[id] = stamp; nu++; }
        }
    }

    // Number of unsaturated laws in the regions in regs for which member(k) is true, and the sum of the weights of the regions
    template <class Member>
    int count_laws(Worker &w, const std::vector<int> &regs, Member member, double &weight) const {
        if (w.law_stamp.empty()) w.law_stamp.assign(size_t(nfb) * nz, 0);
        if (w.fb_stamp.empty()) w.fb_stamp.assign(nfb, 0);
        const int stamp = ++w.stamp;
        int n = 0;
        weight = 0;
        for (size_t k = 0; k < regs.size(); k++) {
            if (!member(k)) continue;
            weight += region_weights[regs[k]];
            int &fb = w.fb_stamp[fb_ids[regs[k]]];
            if (fb == stamp) continue;
            fb = stamp;
            for (int law : lattice->unsaturated_laws(fb_ids[regs[k]])) if (w.law_stamp[law] != stamp) { w.law_stamp[law] = stamp; n++; }
        }
        return n;
    }
    // Cost of a split when lattice expressions are used. The memory of the subtree for a cell with n laws is assumed to be
    // proportional to n^3, and the time to log2(1+n), which is averaged with the weights of the regions. This can give long
    // paths => split the laws evenly instead (balance) if the depth is too large, to limit the worst-case time
    template <class Above, class Below>
    double lattice_cost(Worker &w, const std::vector<int> &regs, Above is_above, Below is_below, bool balance) const {
        double w1, w2;
        const double n1 = count_laws(w, regs, is_above, w1), n2 = count_laws(w, regs, is_below, w2);
        if (balance) return std::max(n1, n2);
        const double time = w1 + w2 > 0 ? (w1 * std::log2(1 + n1) + w2 * std::log2(1 + n2)) / (w1 + w2) : 0;
        return std::round(1e6 * (std::log2(n1 * n1 * n1 + n2 * n2 * n2 + 1e-9) + 0.5 * time)) / 1e6;
    }

    Split split_node(int wid, const Node &node, bool parallel) {
        Worker &w = *workers[wid];
        if (w.fb_stamp.empty()) w.fb_stamp.assign(nfb, 0);
        Split out;
        std::vector<int> hp_ids = candidate_halfplanes(w, node);
        if (hp_ids.empty()) return out;
        const std::vector<int> &regs = node.regs;
        const bool is_root = node.branches.empty(), count_regions = nR == nfb && !clipping;
        bool balance = false; // (compared with when the number of laws is halved in each split)
        if (lattice) {
            double unused;
            const int n = count_laws(w, regs, [](size_t) { return true; }, unused);
            balance = double(node.branches.size()) > std::log2(double(n_free_laws) / std::max(n, 1)) + 2;
        }

        // Find the most promising halfplanes based on the classification of the full regions
        std::vector<std::pair<double, int>> vals(hp_ids.size());
        const int nt = parallel ? int(workers.size()) : 1;
        std::atomic<size_t> next{0};
        run_threads(nt > 1 && hp_ids.size() * regs.size() > 100000 ? nt : 1, [&](int t) {
            Worker &wt = nt > 1 ? *workers[t] : w;
            if (wt.fb_stamp.empty()) wt.fb_stamp.assign(nfb, 0);
            for (size_t j; (j = next++) < hp_ids.size();) {
                const uint64_t *ab = &above[size_t(hp_ids[j]) * words], *be = &below[size_t(hp_ids[j]) * words];
                auto is_above = [&](size_t k) { return (ab[regs[k] >> 6] >> (regs[k] & 63)) & 1; };
                auto is_below = [&](size_t k) { return (be[regs[k] >> 6] >> (regs[k] & 63)) & 1; };
                if (lattice) { vals[j] = {lattice_cost(wt, regs, is_above, is_below, balance), int(j)}; continue; }
                int na, nb, ua, ub;
                count(wt, regs, prim_ids, is_above, na, ua);
                count(wt, regs, prim_ids, is_below, nb, ub);
                vals[j] = {count_regions ? std::max(na, nb) : std::max(ua, ub), int(j)};
            }
        });
        const size_t nc = (is_root && !lattice) || o.n_candidates <= 0 ? 0 : std::min(size_t(o.n_candidates), vals.size());
        if (nc > 0) {
            std::partial_sort(vals.begin(), vals.begin() + nc, vals.end());
            vals.resize(nc);
        } else {
            const double best = std::min_element(vals.begin(), vals.end())->first;
            vals.erase(std::remove_if(vals.begin(), vals.end(), [&](auto &v) { return v.first != best; }), vals.end());
            if (vals.size() > 20) vals.resize(20);
        }
        std::vector<int> cands;
        for (const auto &v : vals) cands.push_back(hp_ids[v.second]);
        if (!lattice && (is_root || vals[0].first <= 1)) {
            out.hp = cands[0];
            for (int s = 0; s < 2; s++)
                for (int i : regs) if (bit(s == 0 ? above : below, words, out.hp, i)) out.regs[s].push_back(i);
            return out;
        }

        // Compare the candidates exactly
        const size_t n = regs.size(), nj = cands.size();
        std::vector<char> side[2] = {std::vector<char>(n * nj), std::vector<char>(n * nj)};
        const double nan = std::numeric_limits<double>::quiet_NaN();
        Vec pts[2] = {Vec(n * nj * nth, nan), Vec(n * nj * nth, nan)};
        // If the workspace cannot fit all branches, only the most recent ones are used (this is conservative)
        int max_len = 0;
        for (int i : regs) max_len = std::max(max_len, CRs[i].A.c);
        const int nbr = std::min(int(node.branches.size()), w.ws.A.c - 1 - max_len);
        next = 0;
        run_threads(n * nj >= 5000 ? nt : 1, [&](int t) {
            FeasWorkspace &ws = (nt > 1 ? *workers[t] : w).ws;
            for (int i = 0; i < nbr; i++) {
                const Branch &b = node.branches[node.branches.size() - nbr + i];
                for (int l = 0; l < nth; l++) ws.A(l, 1 + i) = b.sign * hps(l, b.hp);
                ws.b[1 + i] = b.sign * hps(nth, b.hp) - EPS_GAP;
            }
            for (size_t k0; (k0 = next.fetch_add(16)) < n;)
                for (size_t k = k0; k < std::min(n, k0 + 16); k++) {
                    char *const sk[2] = {&side[0][k * nj], &side[1][k * nj]};
                    double *const pk[2] = {&pts[0][k * nj * nth], &pts[1][k * nj * nth]};
                    classify_region(ws, regs[k], cands, nbr, false, node.wits.get(k, nth), sk, pk);
                }
        });
        // Break ties with several criteria
        struct Score { double v[4]; };
        std::vector<int> left(nj);
        std::vector<Score> scores(nj);
        std::iota(left.begin(), left.end(), 0);
        for (size_t j = 0; j < nj; j++) {
            int n_s[2], prim[2], uniq[2], both = 0, dummy;
            for (int s = 0; s < 2; s++) {
                auto member = [&](size_t k) { return side[s][k * nj + j] != 0; };
                count(w, regs, prim_ids, member, n_s[s], prim[s]);
                count(w, regs, fb_ids, member, dummy, uniq[s]);
            }
            for (size_t k = 0; k < n; k++) both += side[0][k * nj + j] && side[1][k * nj + j];
            const double max_regs = std::max(n_s[0], n_s[1]), max_uniq = std::max(uniq[0], uniq[1]);
            const double main = lattice ? lattice_cost(w, regs, [&](size_t k) { return side[0][k * nj + j] != 0; },
                                                       [&](size_t k) { return side[1][k * nj + j] != 0; }, balance)
                              : count_regions ? max_regs : std::max(prim[0], prim[1]);
            if (clipping || lattice) scores[j] = {{main, max_uniq, double(both), max_regs}};
            else scores[j] = {{main, double(both), max_regs, double(std::min(uniq[0], uniq[1]))}};
        }
        for (int c = 0; c < 4 && left.size() > 1; c++) {
            double best = INFINITY;
            for (int j : left) best = std::min(best, scores[j].v[c]);
            left.erase(std::remove_if(left.begin(), left.end(), [&](int j) { return scores[j].v[c] != best; }), left.end());
        }
        const int j = left[0];
        out.hp = cands[j];
        for (int s = 0; s < 2; s++)
            for (size_t k = 0; k < n; k++) {
                if (!side[s][k * nj + j]) continue;
                const double *pt = &pts[s][(k * nj + j) * nth];
                out.regs[s].push_back(regs[k]);
                out.wits[s].pos.push_back(std::isnan(pt[0]) ? -1 : int(out.wits[s].pts.size() / nth));
                if (!std::isnan(pt[0])) out.wits[s].pts.insert(out.wits[s].pts.end(), pt, pt + nth);
            }
        return out;
    }

    // ---------------------------------------------- Leaves -----------------------------------------------
    Mat cell_normals(const std::vector<Branch> &branches, Vec &b) const {
        Mat A(nth, 0);
        Vec a(nth);
        b.clear();
        for (const Branch &br : branches) {
            for (int l = 0; l < nth; l++) a[l] = br.sign * hps(l, br.hp);
            A.append_col(a.data());
            b.push_back(br.sign * hps(nth, br.hp));
        }
        return A;
    }

    // Is c'th >= t for all th in the intersection of a cell and region i? (point is in the set, or NULL)
    bool is_bounded_below(FeasWorkspace &ws, const Vec &c, double t, const Mat &Ac, const Vec &bc, int i,
                          const double *point) const {
        const double tol = 1e-7;
        const Region &cr = CRs[i];
        double n1 = 0;
        for (double x : c) n1 += std::fabs(x);
        if (-n1 >= t) return true;
        if (point && dot(c.data(), point, nth) < t - tol) return false;
        const double nc = norm2(c.data(), nth);
        const int m1 = Ac.c, m = 1 + m1 + cr.A.c;
        if (nc > 1e-12 && m <= ws.A.c) { // Does {th : c'th <= t} intersect the set?
            for (int l = 0; l < nth; l++) ws.A(l, 0) = c[l] / nc;
            ws.b[0] = t / nc;
            std::copy(Ac.v.begin(), Ac.v.end(), ws.A.col(1));
            std::copy(bc.begin(), bc.end(), ws.b.begin() + 1);
            std::copy(cr.A.v.begin(), cr.A.v.end(), ws.A.col(1 + m1));
            std::copy(cr.b.begin(), cr.b.end(), ws.b.begin() + 1 + m1);
            if (!ws.is_nonempty(m)) return true;
            if (is_inside(ws.point(), ws, m, 1e-8) && dot(c.data(), ws.point(), nth) < t - tol) return false;
        }
        // The minimum is close to t
        Mat A = Ac;
        Vec b = bc, x;
        A.v.insert(A.v.end(), cr.A.v.begin(), cr.A.v.end());
        A.c += cr.A.c;
        b.insert(b.end(), cr.b.begin(), cr.b.end());
        return solve_lp(c, A, b, x) == DAQP_EXIT_OPTIMAL && dot(c.data(), x.data(), nth) >= t; // (false if inconclusive)
    }

    // Feedback that gives the solution in all regions in a cell, or -1 if there is none. For each output, it should
    // equal the law of the region, or - reach the limit if the output is saturated there (with clipping), or - differ
    // by at most max_error
    int compatible_feedback(FeasWorkspace &ws, const std::vector<int> &regs, const std::vector<Branch> &cell,
                            const Witnesses &wits) const {
        std::vector<int> cands, counts;
        std::unordered_map<int, int> pos;
        for (int i : regs) {
            auto it = pos.emplace(fb_ids[i], int(cands.size()));
            if (it.second) { cands.push_back(fb_ids[i]); counts.push_back(0); }
            counts[it.first->second]++;
        }
        if (cands.size() <= 1) return -1;
        if (max_error <= 0 && cands.size() > 4) return -1;
        std::vector<int> order(cands.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return counts[a] > counts[b]; });
        Vec bc;
        const Mat Ac = cell_normals(cell, bc);

        auto compatible_output = [&](const Mat &F, size_t r, int k, double tol) {
            const int i = regs[r];
            const double *f = F.col(k), *g = CRs[i].z.col(k), *pt = wits.get(r, nth);
            double diff = 0, slope = 0;
            for (int l = 0; l <= nth; l++) diff = std::max(diff, std::fabs(f[l] - g[l]));
            if (diff <= o.fb_tol) return true;
            for (int l = 0; l < nth; l++) slope = std::max(slope, std::fabs(g[l]));
            Vec c(nth);
            if (clipping && slope <= o.fb_tol) {
                const double sgn = std::fabs(g[nth] - lims(k, 1)) <= o.fb_tol ? 1
                                 : std::fabs(g[nth] - lims(k, 0)) <= o.fb_tol ? -1 : 0;
                if (sgn != 0) {
                    for (int l = 0; l < nth; l++) c[l] = sgn * f[l];
                    return is_bounded_below(ws, c, sgn * (lims(k, sgn > 0) - f[nth]) - std::max(1e-8, tol), Ac, bc, i, pt);
                }
            }
            if (!(tol > 0)) return false;
            for (double sgn : {-1.0, 1.0}) {
                for (int l = 0; l < nth; l++) c[l] = sgn * (f[l] - g[l]);
                if (!is_bounded_below(ws, c, -sgn * (f[nth] - g[nth]) - tol, Ac, bc, i, pt)) return false;
            }
            return true;
        };
        auto is_compatible = [&](int fid, double tol) {
            for (size_t r = 0; r < regs.size(); r++) {
                if (fb_ids[regs[r]] == fid) continue;
                for (int k = 0; k < nz; k++) if (!compatible_output(feedback(fid), r, k, tol)) return false;
            }
            return true;
        };
        if (max_error > 0) {
            // Discard feedbacks with a too large error at known points before solving LPs
            auto too_large = [&](int fid) {
                for (size_t r = 0; r < regs.size(); r++) {
                    const double *pt = wits.get(r, nth);
                    for (int k = 0; pt && k < nz; k++) {
                        double z = dot(feedback(fid).col(k), pt, nth) + feedback(fid)(nth, k);
                        if (clipping) z = std::min(std::max(z, lims(k, 0)), lims(k, 1));
                        const double *g = CRs[regs[r]].z.col(k);
                        if (std::fabs(z - dot(g, pt, nth) - g[nth]) > max_error) return true;
                    }
                }
                return false;
            };
            int ncheck = 0;
            for (int q : order) {
                if (too_large(cands[q])) continue;
                if (is_compatible(cands[q], max_error)) return cands[q];
                if (++ncheck == 8) break;
            }
        }
        if (!clipping || cands.size() > 4) return -1;
        for (int q : order) if (is_compatible(cands[q], 0.0)) return cands[q];
        return -1;
    }

    // Regions can overlap slightly => use the feedback of the region that covers most of the cell
    int dominating_feedback(const Node &node) const {
        Vec bc, x;
        const Mat Ac = cell_normals(node.branches, bc);
        double best = -INFINITY;
        int best_reg = node.regs[0];
        for (int i : node.regs) {
            const double radius = largest_ball({{&Ac, &bc, Ac.c}, {&CRs[i].A, &CRs[i].b, CRs[i].A.c}}, x);
            if (radius > best) { best = radius; best_reg = i; }
        }
        return fb_ids[best_reg];
    }

    // ------------------------------------------------ Tree -----------------------------------------------
    int n_feedbacks(const std::vector<int> &regs) const { // (0, 1, or 2 if there are several)
        if (regs.empty()) return 0;
        for (int i : regs) if (fb_ids[i] != fb_ids[regs[0]]) return 2;
        return 1;
    }

    // Split a node and check if the children are leaves (can be done in parallel for several nodes)
    Split process(int wid, const Node &node, bool parallel) {
        Split s = split_node(wid, node, parallel);
        if (s.hp < 0) { s.leaf[0] = dominating_feedback(node); return s; }
        for (int c = 0; c < 2; c++) {
            const int nf = n_feedbacks(s.regs[c]);
            if (nf == 0 && lattice) { s.leaf[c] = EMPTY_LEAF; continue; }
            if (nf < 2) { s.leaf[c] = fb_ids[nf == 0 ? node.regs[0] : s.regs[c][0]]; continue; }
            if (!clipping && max_error <= 0 && !lattice) continue;
            std::vector<Branch> cell = node.branches;
            add_branch(cell, {s.hp, c == 0 ? -1 : 1});
            if (clipping || max_error > 0) s.leaf[c] = compatible_feedback(workers[wid]->ws, s.regs[c], cell, s.wits[c]);
            if (s.leaf[c] < 0) s.lattice[c] = lattice_leaf(wid, s.regs[c], cell, s.wits[c]);
        }
        return s;
    }
    // Lattice expressions that can be used in a cell (NULL if there are none)
    std::unique_ptr<LatticeBuilder::Candidate> lattice_leaf(int wid, const std::vector<int> &regs, const std::vector<Branch> &cell,
                                                            const Witnesses &wits) const {
        if (!lattice) return nullptr;
        auto c = std::make_unique<LatticeBuilder::Candidate>();
        Vec bc;
        const Mat Ac = cell_normals(cell, bc);
        std::vector<const double *> points;
        for (size_t k = 0; k < regs.size(); k++) points.push_back(wits.get(k, nth));
        if (!lattice->find_leaf(workers[wid]->ws, regs, Ac, bc, points, *c)) return nullptr;
        return c;
    }
    // Number of the leaf with the given lattice expressions
    int leaf_id(LatticeBuilder::Candidate &c) {
        std::vector<int> ids;
        for (Mat &F : c.laws) {
            const auto it = new_law_ids.emplace(F.v, int(new_laws.size()));
            if (it.second) new_laws.push_back(std::move(F));
            ids.push_back(nfb + it.first->second);
        }
        for (Lattice &l : c.leaf) renumber(l, [&](int j) { return j < nfb ? j : ids[j - nfb]; });
        const auto it = lattice_ids.emplace(c.leaf, int(lattice_leaves.size()));
        if (it.second) lattice_leaves.push_back(c.leaf);
        return nfb + it.first->second;
    }
    template <class Map> static void renumber(Lattice &l, Map map) {
        for (auto &t : l.terms) {
            for (int &j : t) j = map(j);
            std::sort(t.begin(), t.end());
        }
        std::sort(l.terms.begin(), l.terms.end());
    }
    static void add_branch(std::vector<Branch> &branches, Branch b) {
        if (std::find(branches.begin(), branches.end(), b) == branches.end()) branches.push_back(b);
    }
    // Add the result of process to the tree
    void insert(Node &&node, Split &&s, std::vector<Node> &pending) {
        depth = std::max(depth, int(node.branches.size()));
        if (s.hp < 0) { hp_list[node.id] = s.leaf[0]; return; }
        const int next = int(hp_list.size());
        hp_list[node.id] = s.hp;
        child[node.id] = next;
        for (int c = 0; c < 2; c++) {
            if (s.lattice[c]) s.leaf[c] = leaf_id(*s.lattice[c]);
            hp_list.push_back(s.leaf[c]); child.push_back(-1);
        }
        for (int c = 0; c < 2; c++) {
            if (s.leaf[c] != -1) continue;
            Node n{next + c, std::move(s.regs[c]), node.branches, std::move(s.wits[c])};
            add_branch(n.branches, {s.hp, c == 0 ? -1 : 1});
            pending.push_back(std::move(n));
        }
    }

    // Returns false if the callback stops the computations
    bool explore() {
        Callback callback(o.callback, o.callback_data);
        hp_list = {-1}; child = {-1};
        std::vector<int> all(nR);
        std::iota(all.begin(), all.end(), 0);
        if (const auto c = lattice_leaf(0, all, {}, {})) { hp_list[0] = leaf_id(*c); return true; }
        std::vector<Node> pending;
        pending.push_back({0, std::move(all), {}, {}});
        const int nt = int(workers.size());
        // Start with parallelizing the work in each node (breadth first), and then process several nodes in parallel.
        while (!pending.empty() && (nt == 1 || pending.size() < size_t(2 * nt))) {
            if (callback.stop(PDAQP_PHASE_TREE, (long long)hp_list.size(), (long long)pending.size())) return false;
            const size_t k = nt == 1 ? pending.size() - 1 : 0;
            Node node = std::move(pending[k]);
            pending.erase(pending.begin() + k);
            Split s = process(0, node, nt > 1);
            insert(std::move(node), std::move(s), pending);
        }
        if (pending.empty()) return true;
        std::mutex mtx;
        std::condition_variable cv;
        int busy = 0;
        bool failed = false, interrupted = false;
        run_threads(nt, [&](int wid) {
            std::unique_lock<std::mutex> lock(mtx);
            while (true) {
                const auto ready = [&] { return !pending.empty() || busy == 0 || failed; };
                if (wid == 0) { // Also call the callback while waiting. (Unlocked, since it can be slow)
                    const bool is_ready = cv.wait_for(lock, std::chrono::milliseconds(50), ready);
                    const long long n_nodes = (long long)hp_list.size(), n_pending = (long long)pending.size();
                    lock.unlock();
                    const bool stop = callback.stop(PDAQP_PHASE_TREE, n_nodes, n_pending);
                    lock.lock();
                    if (stop) { interrupted = failed = true; cv.notify_all(); }
                    else if (!is_ready || !ready()) continue;
                } else cv.wait(lock, ready);
                if (pending.empty() || failed) return;
                Node node = std::move(pending.back());
                pending.pop_back();
                busy++;
                lock.unlock();
                try {
                    Split s = process(wid, node, false);
                    lock.lock();
                    insert(std::move(node), std::move(s), pending);
                } catch (...) {
                    if (!lock.owns_lock()) lock.lock();
                    failed = true; busy--;
                    cv.notify_all();
                    throw;
                }
                busy--;
                if (busy == 0 || !pending.empty()) cv.notify_all();
            }
        });
        return !interrupted;
    }

    // Convert the tree to a DAG where identical subtrees are shared, with the internal nodes in breadth-first order.
    // Returns the root feedback if the root is a leaf (otherwise -1). Leaves without regions are replaced by their siblings
    int fold(std::vector<int> &hp_out, std::vector<int> &children) const {
        struct Key {
            int hp, l, r;
            bool operator==(const Key &o) const { return hp == o.hp && l == o.l && r == o.r; }
        };
        struct Hash {
            size_t operator()(const Key &k) const {
                uint64_t h = uint64_t(uint32_t(k.hp)) * 0x9E3779B97F4A7C15ull;
                h = (h ^ (h >> 32) ^ uint32_t(k.l)) * 0xBF58476D1CE4E5B9ull;
                h = (h ^ (h >> 32) ^ uint32_t(k.r)) * 0x94D049BB133111EBull;
                return size_t(h ^ (h >> 31));
            }
        };
        constexpr int EMPTY = INT_MIN;
        std::vector<int> canon(hp_list.size()); // >= 0: internal node, < 0: -1-feedback
        std::vector<Key> nodes;
        std::unordered_map<Key, int, Hash> ids;
        for (int i = int(hp_list.size()) - 1; i >= 0; i--) { // (children are stored after their parent)
            if (child[i] < 0) { canon[i] = hp_list[i] == EMPTY_LEAF ? EMPTY : -1 - hp_list[i]; continue; }
            const Key key{hp_list[i], canon[child[i]], canon[child[i] + 1]};
            if (key.l == key.r || key.r == EMPTY) { canon[i] = key.l; continue; }
            if (key.l == EMPTY) { canon[i] = key.r; continue; }
            auto it = ids.emplace(key, int(nodes.size()));
            if (it.second) nodes.push_back(key);
            canon[i] = it.first->second;
        }
        if (canon[0] < 0) return canon[0] == EMPTY ? INT_MAX : -1 - canon[0];
        std::vector<int> queue{canon[0]}, new_id(nodes.size(), -1);
        new_id[canon[0]] = 0;
        for (size_t k = 0; k < queue.size(); k++)
            for (int c : {nodes[queue[k]].l, nodes[queue[k]].r})
                if (c >= 0 && new_id[c] < 0) { new_id[c] = int(queue.size()); queue.push_back(c); }
        const int N = int(queue.size());
        for (int q : queue) {
            hp_out.push_back(nodes[q].hp);
            for (int c : {nodes[q].l, nodes[q].r}) children.push_back(c >= 0 ? new_id[c] : N - 1 - c);
        }
        return -1;
    }

    // Set the leaves in a folded tree with lattice expressions, and the (normalized) feedbacks that these use. The numbering
    // does not depend on the order in which the nodes were processed. law_map is as in find_laws
    Mat tree_laws;
    void set_leaves(pdaqp_tree &tree, int root, std::vector<int> &law_map, const Mat &samples, int nt) const {
        const int N = int(tree.hp_list.size());
        std::vector<int> new_id(size_t(nfb) + lattice_leaves.size(), -1);
        auto add_leaf = [&](int id) {
            if (new_id[id] < 0) {
                new_id[id] = int(tree.leaves.size());
                tree.leaves.push_back(id < nfb ? lattice->single_law_leaf(id) : lattice_leaves[id - nfb]);
            }
            return new_id[id];
        };
        if (root >= 0) add_leaf(root);
        for (int &c : tree.children) if (c >= N) c = N + add_leaf(c - N);
        // Number the feedbacks: first the ones from the regions, and then the new ones (sorted by their elements)
        std::vector<char> is_used(size_t(nfb) + new_laws.size(), 0);
        for (const Leaf &leaf : tree.leaves) for (const Lattice &l : leaf) for (int f : l.laws()) is_used[f] = 1;
        std::vector<int> fb_map(is_used.size(), -1);
        int nf = 0;
        tree.feedbacks = Mat(nth + 1, 0);
        auto add_feedback = [&](int f, const Mat &z) {
            if (!is_used[f]) return;
            fb_map[f] = nf++;
            for (int k = 0; k < nz; k++) tree.feedbacks.append_col(z.col(k));
        };
        for (int f = 0; f < nfb; f++) add_feedback(f, feedback(f));
        for (const auto &x : new_law_ids) add_feedback(nfb + x.second, new_laws[x.second]); // (sorted)
        for (const Leaf &leaf : tree.leaves)
            for (int k = 0; k < nz; k++) for (int f : leaf[k].laws()) if (f < nfb) law_map[size_t(f) * nz + k] = fb_map[f] * nz + k;
        for (int f = 0; f < nfb; f++) { // (laws that are represented by another one)
            const Leaf leaf = lattice->single_law_leaf(f);
            for (int k = 0; k < nz; k++) law_map[size_t(f) * nz + k] = law_map[size_t(leaf[k].terms[0][0]) * nz + k];
        }
        for (Leaf &leaf : tree.leaves) for (Lattice &l : leaf) renumber(l, [&](int f) { return fb_map[f]; });
        // Order the laws based on what is evaluated in each leaf
        std::vector<std::vector<int>> points(tree.leaves.size());
        for (int i = 0; i < samples.c; i++) {
            int id = 0;
            while (id < N) {
                const double *a = hps.col(tree.hp_list[id]);
                id = tree.children[2 * size_t(id) + (dot(a, samples.col(i), nth) <= a[nth])];
            }
            points[id - N].push_back(i);
        }
        order_leaves(tree.leaves, points, samples, tree.feedbacks, tree.clipping, nt);
    }
    // The laws (and limits) for each output that are used in the leaves
    void laws_in_tree(const pdaqp_tree &tree, int nf, std::vector<std::vector<int>> &ids, std::vector<Mat> &laws) const {
        ids.assign(nz, {}); laws.assign(nz, Mat(nth + 1, 0));
        for (int k = 0; k < nz; k++) {
            for (const Leaf &leaf : tree.leaves) for (int f : leaf[k].laws()) ids[k].push_back(f * nz + k);
            std::sort(ids[k].begin(), ids[k].end());
            ids[k].erase(std::unique(ids[k].begin(), ids[k].end()), ids[k].end());
            for (int id : ids[k]) laws[k].append_col(tree_laws.col(id));
            Vec x(nth + 1, 0.0);
            for (int side = 0; side < 2 && clipping; side++) {
                if (!(std::fabs(lims(k, side)) < 1e29)) continue;
                x[nth] = lims(k, side);
                ids[k].push_back((nf + side) * nz + k);
                laws[k].append_col(x.data());
            }
        }
    }
};

// The nonempty intersections of the regions (shrunk) and th[k] >= 0
std::vector<Region> limit_regions(const std::vector<Region> &CRs, int k) {
    const int nth = CRs[0].A.r;
    int max_len = 0;
    for (const Region &cr : CRs) max_len = std::max(max_len, cr.A.c);
    FeasWorkspace ws(nth, max_len + 1, nth / 2.0);
    set_tree_tolerances(ws);
    std::vector<Region> half;
    Vec e(nth, 0.0);
    e[k] = -1;
    for (const Region &cr : CRs) {
        const int nc = cr.A.c;
        std::copy(cr.A.v.begin(), cr.A.v.end(), ws.A.v.begin());
        std::copy_n(e.data(), nth, ws.A.col(nc));
        for (int i = 0; i < nc; i++) ws.b[i] = cr.b[i] - EPS_GAP;
        ws.b[nc] = -EPS_GAP;
        if (!ws.is_nonempty(nc + 1)) continue;
        Region r;
        r.A = cr.A; r.b = cr.b; r.z = cr.z;
        r.A.append_col(e.data()); r.b.push_back(0.0);
        r.th.assign(ws.point(), ws.point() + nth);
        half.push_back(std::move(r));
    }
    return half;
}

// Transform a'th - b (sign = 1) or z'[th;1] (sign = -1) to the original parameters
void denormalize(double *x, const Vec &scaling, const Vec &center, double sign) {
    const int nth = int(scaling.size());
    for (int l = 0; l < nth; l++) { x[l] *= scaling[l]; x[nth] += sign * center[l] * x[l]; }
}
} // namespace

void remove_invalid_laws(pdaqp_tree &t) {
    const int nth = t.nth, n_laws = t.feedbacks.c, n_limits = int(t.clipping.v.size());
    Vec laws[2];
    for (int h = 0; h < t.halfplanes.c; h++) {
        int *ids = &t.hp_laws[2 * size_t(h)];
        bool valid = true;
        for (int s = 0; s < 2 && valid; s++) {
            laws[s].assign(nth + 1, 0.0);
            if (ids[s] < 0 || ids[s] >= n_laws + n_limits) valid = false;
            else if (ids[s] < n_laws) std::copy_n(t.feedbacks.col(ids[s]), nth + 1, laws[s].begin());
            else laws[s][nth] = t.clipping.v[ids[s] - n_laws];
        }
        if (valid) { // law0 - law1 = s*[a;-b] for some s > 0?
            const double *a = t.halfplanes.col(h);
            double num = 0, den = 0, size = 0;
            for (int l = 0; l < nth; l++) { num += (laws[0][l] - laws[1][l]) * a[l]; den += a[l] * a[l]; size = std::max(size, std::fabs(a[l])); }
            const double s = num / den;
            valid = s > 0;
            for (int l = 0; l <= nth && valid; l++) {
                const double x = l < nth ? s * a[l] : -s * a[l];
                valid = std::fabs(laws[0][l] - laws[1][l] - x) <= 1e-6 * (std::fabs(laws[0][l]) + std::fabs(laws[1][l]) + std::fabs(x) + s * size);
            }
        }
        if (!valid) { ids[0] = ids[1] = -1; t.hp_amps[h] = INFINITY; }
    }
}

} // namespace pdaqp

void pdaqp_tree::finalize() {
    is_minmax.clear(); term_start.clear(); law_start.clear(); law_ids.clear();
    if (!leaves.empty()) { term_start.push_back(0); law_start.push_back(0); }
    for (const auto &leaf : leaves)
        for (const pdaqp::Lattice &l : leaf) {
            is_minmax.push_back(l.is_minmax);
            for (const auto &t : l.terms) {
                law_ids.insert(law_ids.end(), t.begin(), t.end());
                law_start.push_back(int(law_ids.size()));
            }
            term_start.push_back(int(law_start.size()) - 1);
        }
    // Longest path from the root, where the nodes are processed after all of their parents
    const int N = int(hp_list.size());
    std::vector<int> n_parents(N, 0), level(N, 0), queue;
    for (int c : children) if (c < N) n_parents[c]++;
    worst_case_rows = 0;
    auto visit_leaf = [&](int i, int n_halfplanes) {
        int n = n_out + n_dual;
        if (!leaves.empty()) { n = 0; for (const pdaqp::Lattice &l : leaves[i]) n += int(l.laws().size()); }
        worst_case_rows = std::max(worst_case_rows, n_halfplanes + n);
    };
    if (N == 0) visit_leaf(0, 0);
    else queue.push_back(0);
    for (size_t k = 0; k < queue.size(); k++) {
        const int i = queue[k];
        for (int s = 0; s < 2; s++) {
            const int c = children[2 * size_t(i) + s];
            if (c >= N) { visit_leaf(c - N, level[i] + 1); continue; }
            level[c] = std::max(level[c], level[i] + 1);
            if (--n_parents[c] == 0) queue.push_back(c);
        }
    }
}

namespace pdaqp {
void interior_point(Region &cr) {
    const int nth = cr.A.r, nc = cr.A.c;
    FeasWorkspace ws(nth, nc + 1, nth / 2.0);
    set_tree_tolerances(ws);
    std::copy(cr.A.v.begin(), cr.A.v.end(), ws.A.v.begin());
    for (int i = 0; i < nc; i++) ws.b[i] = cr.b[i] - EPS_GAP;
    if (ws.is_nonempty(nc)) std::copy_n(ws.point(), nth, cr.th.begin());
}

pdaqp_status build_tree(const pdaqp_solution &sol, const pdaqp_tree_options &o, pdaqp_tree &tree) {
    if (sol.info.status != PDAQP_SOLVED) return sol.info.status;
    if (sol.regions.empty() || o.lattice < 0 || o.lattice > 16) return PDAQP_INVALID_INPUT;
    const Problem &p = sol.prob;
    const int nth = tree.nth = p.nth, nz = tree.n_out = p.HinvF.c;
    const bool has_limits = std::any_of(p.out_lims.v.begin(), p.out_lims.v.end(), [](double l) { return std::fabs(l) < 1e29; });
    const bool clipping = !o.dual && (o.clipping < 0 ? has_limits : o.clipping != 0);
    if (clipping) tree.clipping = p.out_lims;
    const int nt = thread_count(o.num_threads);

    // Only consider half of the parameters if the solution is symmetric
    const std::vector<Region> *CRs = &sol.regions;
    std::vector<Region> half;
    if (o.dual) { // The dual variables are seen as additional outputs
        tree.n_dual = p.m;
        half = sol.regions;
        for (Region &cr : half) {
            if (cr.lam.c != int(cr.AS.size())) return PDAQP_INVALID_INPUT; // (the dual has not been stored)
            cr.z.v.resize(size_t(nth + 1) * (nz + p.m), 0.0);
            cr.z.c = nz + p.m;
            for (int k = 0; k < cr.lam.c; k++) std::copy_n(cr.lam.col(k), nth + 1, cr.z.col(nz + cr.AS[k]));
        }
        CRs = &half;
    } else if (o.symmetry != 0 && sol.info.symmetric && sol.regions.size() > 1) {
        Vec out_center(nz);
        for (int k = 0; k < nz; k++) out_center[k] = std::fabs(p.HinvF(nth, k)) < 1e-12 ? 0.0 : p.HinvF(nth, k);
        auto is_zero = [](const Vec &v) { return std::all_of(v.begin(), v.end(), [](double x) { return x == 0; }); };
        if (o.symmetry > 0 || (is_zero(sol.center) && is_zero(out_center))) {
            std::vector<std::vector<Region>> halves(nth);
            std::atomic<int> next{0};
            run_threads(std::min(nt, nth), [&](int) { for (int k; (k = next++) < nth;) halves[k] = limit_regions(sol.regions, k); });
            int best = 0;
            for (int k = 1; k < nth; k++) if (halves[k].size() < halves[best].size()) best = k;
            half = std::move(halves[best]);
            if (half.empty()) return PDAQP_ERROR;
            CRs = &half;
            tree.mirror_id = best; tree.center = sol.center; tree.out_center = out_center;
        }
    }
    auto add_feedback = [&](const Mat &z) {
        tree.feedbacks.r = tree.duals.r = nth + 1;
        for (int k = 0; k < z.c; k++) {
            Mat &laws = k < nz ? tree.feedbacks : tree.duals;
            laws.append_col(z.col(k));
            denormalize(laws.col(laws.c - 1), sol.scaling, sol.center, -1);
        }
    };
    tree.halfplanes = Mat(nth + 1, 0);
    if (CRs->size() == 1) { add_feedback((*CRs)[0].z); tree.finalize(); return PDAQP_SOLVED; }

    Builder b(*CRs, o, clipping, p.out_lims);
    b.find_halfplanes();
    b.find_feedbacks();
    b.keep_separating_halfplanes();
    if (double(b.hps.v.size()) + double(b.nfb) * double((nth + 1) * (nz + tree.n_dual)) > o.max_reals) return PDAQP_REGION_LIMIT;

    // With clipping, regions where all outputs are saturated do not need to be separated from other regions, as long
    // as the clipped feedback of the leaf gives the saturated value
    b.prim_ids = b.fb_ids;
    for (int i = 0; clipping && i < b.nR; i++) {
        const Mat &z = b.feedback(b.fb_ids[i]);
        bool saturated = true;
        for (int k = 0; k < nz && saturated; k++) {
            for (int l = 0; l < nth; l++) saturated &= std::fabs(z(l, k)) <= 1e-5;
            saturated &= std::fabs(z(nth, k) - p.out_lims(k, 0)) <= 1e-5 || std::fabs(z(nth, k) - p.out_lims(k, 1)) <= 1e-5;
        }
        if (saturated) b.prim_ids[i] = -1;
    }
    int max_len = 0;
    for (const Region &cr : *CRs) max_len = std::max(max_len, cr.A.c);
    b.max_error = o.dual ? 0.0 : o.max_error;
    const bool use_lattice = o.lattice > 0 && !o.dual && !(b.max_error > 0);
    for (int k = 0; k < nt; k++) b.workers.push_back(std::make_unique<Worker>(nth, std::max(use_lattice ? 400 : 250, 2 * max_len + 1)));
    Mat samples;
    if (use_lattice) {
        std::vector<const Mat *> fbs;
        for (int f = 0; f < b.nfb; f++) fbs.push_back(&b.feedback(f));
        b.lattice = std::make_unique<LatticeBuilder>(*CRs, fbs, b.fb_ids, tree.clipping, o.lattice, o.max_rows, o.fb_tol, p);
        samples = sample_parameters(*CRs, tree.mirror_id, nt, b.region_weights);
        for (double &w : b.region_weights) w += 1e-3;
        std::vector<int> all(b.nR);
        std::iota(all.begin(), all.end(), 0);
        double unused;
        b.n_free_laws = b.count_laws(*b.workers[0], all, [](size_t) { return true; }, unused);
    }
    if (!b.classify_full_regions() || !b.explore()) return PDAQP_INTERRUPTED;

    tree.depth = b.depth;
    const int root = b.fold(tree.hp_list, tree.children);
    const int N = int(tree.hp_list.size());
    std::vector<int> hp_map(b.nh, -1), law_map(size_t(b.nfb) * nz, -1);
    for (int h : tree.hp_list) hp_map[h] = 0;
    int nf = 0;
    if (use_lattice) {
        if (root == INT_MAX) return PDAQP_ERROR; // (all leaves are empty)
        b.set_leaves(tree, root, law_map, samples, nt);
        const Mat laws = std::move(tree.feedbacks);
        tree.feedbacks = Mat();
        nf = laws.c / nz;
        for (int f = 0; f < nf; f++) {
            Mat F(nth + 1, nz);
            std::copy_n(laws.col(f * nz), F.v.size(), F.v.begin());
            add_feedback(F);
        }
        b.tree_laws = laws;
        if (root >= 0) { tree.finalize(); return PDAQP_SOLVED; }
    } else {
        if (root >= 0) { add_feedback(b.feedback(root)); tree.finalize(); return PDAQP_SOLVED; }
        // Only store halfplanes and feedbacks that are used
        std::vector<int> fb_map(b.nfb, -1);
        for (int c : tree.children) if (c >= N) fb_map[c - N] = 0;
        for (int f = 0; f < b.nfb; f++) if (fb_map[f] >= 0) { fb_map[f] = nf++; add_feedback(b.feedback(f)); }
        for (int &c : tree.children) if (c >= N) c = N + fb_map[c - N];
        for (int f = 0; f < b.nfb; f++) for (int k = 0; k < nz && fb_map[f] >= 0; k++) law_map[size_t(f) * nz + k] = fb_map[f] * nz + k;
    }
    // All laws in the tree (including limits) for each output, if lattice expressions are used
    std::vector<std::vector<int>> law_ids;
    std::vector<Mat> laws_k;
    if (use_lattice) b.laws_in_tree(tree, nf, law_ids, laws_k);
    const auto neighbors = b.neighboring_feedbacks();
    for (int h = 0; h < b.nh; h++) {
        if (hp_map[h] < 0) continue;
        int laws[2];
        double amp;
        b.find_laws(h, neighbors[h], law_map, nf, nz, laws, amp);
        if (use_lattice && laws[0] < 0) b.find_laws_in_tree(h, law_ids, laws_k, laws, amp);
        tree.hp_laws.insert(tree.hp_laws.end(), laws, laws + 2);
        tree.hp_amps.push_back(amp);
        hp_map[h] = tree.halfplanes.c;
        tree.halfplanes.append_col(b.hps.col(h));
        denormalize(tree.halfplanes.col(tree.halfplanes.c - 1), sol.scaling, sol.center, 1);
    }
    for (int &h : tree.hp_list) h = hp_map[h];
    tree.finalize();
    return PDAQP_SOLVED;
}
} // namespace pdaqp
