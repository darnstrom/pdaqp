#include "internal.hpp"
#include <algorithm>
#include <memory>

// Exceptions (e.g. std::bad_alloc) are not allowed to propagate through the C interface
template <class F> static pdaqp_status guarded(F f) {
    try { return f(); } catch (...) { return PDAQP_ERROR; }
}
template <class T> static const T *data_or_null(const std::vector<T> &v) { return v.empty() ? nullptr : v.data(); }

namespace pdaqp {
bool ParameterMap::set(int n_parameters, const int *ids, const double *values, int nth) {
    n = nth;
    if (!ids) return n_parameters == 0 || n_parameters == nth;
    n = n_parameters;
    free_ids.assign(ids, ids + nth);
    for (int k = 0; k < nth; k++) if (ids[k] < 0 || ids[k] >= n || (k > 0 && ids[k] <= ids[k - 1])) return false;
    if (n == nth) free_ids.clear();
    else if (values) fixed.assign(values, values + n);
    return n == nth || values;
}
void ParameterMap::expand(const Vec &th, double *full) const {
    if (!free_ids.empty()) std::copy(fixed.begin(), fixed.end(), full);
    for (size_t k = 0; k < th.size(); k++) full[free_ids.empty() ? k : size_t(free_ids[k])] = th[k];
}
} // namespace pdaqp

extern "C" {
int pdaqp_abi_version(void) { return PDAQP_ABI_VERSION; }
void pdaqp_default_options(pdaqp_options *o) {
    *o = {1e-12, 1e-12, 1e5, 1e12, 1000, 1, 0, 1, 1, 1, 0, 1e6, 0, -1, nullptr, 0, nullptr, nullptr, nullptr, nullptr};
}
void pdaqp_default_tree_options(pdaqp_tree_options *o) {
    *o = {1e-8, 1e-5, 0.0, 1e12, -1, -1, 20, 0, 0, 0, 20, nullptr, nullptr};
}

pdaqp_status pdaqp_solve(const pdaqp_problem *prob, const pdaqp_theta *theta, const pdaqp_options *opts, pdaqp_solution **sol) {
    if (!sol) return PDAQP_INVALID_INPUT;
    *sol = nullptr;
    if (!prob || !theta) return PDAQP_INVALID_INPUT;
    return guarded([&] {
        pdaqp_options o;
        if (opts) o = *opts; else pdaqp_default_options(&o);
        auto s = std::make_unique<pdaqp_solution>();
        const pdaqp_status status = pdaqp::solve(*prob, *theta, o, *s);
        if (status >= 0) *sol = s.release();
        return status;
    });
}
pdaqp_status pdaqp_create_solution(const pdaqp_solution_data *data, pdaqp_solution **sol) {
    if (!sol) return PDAQP_INVALID_INPUT;
    *sol = nullptr;
    if (!data) return PDAQP_INVALID_INPUT;
    return guarded([&] {
        const pdaqp_solution_data &d = *data;
        const int nth = d.nth, nz = d.n_out;
        if (nth <= 0 || nz <= 0 || d.n_constraints < 0 || d.n_regions < 0 || !d.scaling || !d.center || (d.n_regions > 0 && !d.regions))
            return PDAQP_INVALID_INPUT;
        auto s = std::make_unique<pdaqp_solution>();
        pdaqp::Problem &p = s->prob;
        p.nth = nth; p.m = d.n_constraints;
        p.out.resize(nz);
        p.HinvF = pdaqp::Mat(nth + 1, nz);
        p.out_lims = pdaqp::Mat(nz, 2);
        for (int k = 0; k < nz; k++) {
            p.out[k] = k;
            p.out_lims(k, 0) = d.out_limits ? d.out_limits[k] : -1e30;
            p.out_lims(k, 1) = d.out_limits ? d.out_limits[k + nz] : 1e30;
            if (d.out_center) p.HinvF(nth, k) = d.out_center[k];
        }
        s->scaling.assign(d.scaling, d.scaling + nth);
        s->center.assign(d.center, d.center + nth);
        for (double x : s->scaling) if (!(x > 0)) return PDAQP_INVALID_INPUT;
        if (!s->params.set(d.n_parameters, d.free_ids, d.fixed_values, nth)) return PDAQP_INVALID_INPUT;
        for (long long i = 0; i < d.n_regions; i++) {
            const pdaqp_critical_region &r = d.regions[i];
            if (r.n_active < 0 || r.nc < 0 || (r.n_active > 0 && !r.active_set) || (r.nc > 0 && (!r.A || !r.b)) || !r.Z)
                return PDAQP_INVALID_INPUT;
            pdaqp::Region cr;
            cr.AS.assign(r.active_set, r.active_set + r.n_active);
            for (int id : cr.AS) if (id < 0 || id >= d.n_constraints) return PDAQP_INVALID_INPUT;
            auto load = [&](pdaqp::Mat &X, const double *x, int rows, int cols) {
                X = pdaqp::Mat(rows, cols);
                std::copy_n(x, X.v.size(), X.v.begin());
            };
            load(cr.A, r.A, nth, r.nc);
            cr.b.assign(r.b, r.b + r.nc);
            load(cr.z, r.Z, nth + 1, nz);
            if (r.Lam) load(cr.lam, r.Lam, nth + 1, r.n_active);
            cr.th.assign(nth, 0.0);
            if (r.th) std::copy_n(r.th, nth, cr.th.begin());
            else pdaqp::interior_point(cr);
            s->regions.push_back(std::move(cr));
        }
        s->info.status = PDAQP_SOLVED;
        s->info.nth = nth; s->info.n_parameters = s->params.n; s->info.n_out = nz; s->info.n_constraints = p.m;
        s->info.n_regions = d.n_regions;
        s->info.symmetric = d.out_center != nullptr;
        *sol = s.release();
        return PDAQP_SOLVED;
    });
}
void pdaqp_get_info(const pdaqp_solution *sol, pdaqp_info *info) { *info = sol->info; }
int pdaqp_get_region(const pdaqp_solution *sol, long long i, pdaqp_critical_region *r) {
    if (i < 0 || i >= (long long)sol->regions.size()) return 0;
    const pdaqp::Region &cr = sol->regions[i];
    *r = {int(cr.AS.size()), cr.A.c, cr.AS.data(), cr.A.v.data(), cr.b.data(), cr.z.v.data(), data_or_null(cr.lam.v), cr.th.data()};
    return 1;
}
void pdaqp_get_transform(const pdaqp_solution *sol, const double **scaling, const double **center) {
    *scaling = sol->scaling.data(); *center = sol->center.data();
}
const double *pdaqp_get_output_limits(const pdaqp_solution *sol) { return sol->prob.out_lims.v.data(); }
const int *pdaqp_get_constraint_ids(const pdaqp_solution *sol) {
    return sol->constraint_ids.empty() ? nullptr : sol->constraint_ids.data();
}
const int *pdaqp_get_free_ids(const pdaqp_solution *sol) { return data_or_null(sol->params.free_ids); }
void pdaqp_free_solution(pdaqp_solution *sol) { delete sol; }

pdaqp_status pdaqp_build_tree(const pdaqp_solution *sol, const pdaqp_tree_options *opts, pdaqp_tree **tree) {
    if (!tree) return PDAQP_INVALID_INPUT;
    *tree = nullptr;
    if (!sol) return PDAQP_INVALID_INPUT;
    return guarded([&] {
        pdaqp_tree_options o;
        if (opts) o = *opts; else pdaqp_default_tree_options(&o);
        auto t = std::make_unique<pdaqp_tree>();
        t->params = sol->params;
        const pdaqp_status status = pdaqp::build_tree(*sol, o, *t);
        if (status == PDAQP_SOLVED) *tree = t.release();
        return status;
    });
}
pdaqp_status pdaqp_create_tree(const pdaqp_tree_data *data, pdaqp_tree **tree) {
    if (!tree) return PDAQP_INVALID_INPUT;
    *tree = nullptr;
    if (!data) return PDAQP_INVALID_INPUT;
    return guarded([&] {
        const pdaqp_tree_data &d = *data;
        const int nth = d.nth, nz = d.n_out, N = d.n_nodes, nh = d.n_halfplanes, nf = d.n_feedbacks;
        const int n_leaves = d.n_leaves > 0 ? d.n_leaves : nf;
        if (nth <= 0 || nz <= 0 || N < 0 || nh < 0 || nf <= 0 || d.n_dual < 0 || !d.feedbacks || (d.n_dual > 0 && !d.duals) ||
            (N > 0 && (!d.halfplanes || !d.hp_list || !d.children)) || d.mirror_id >= nth ||
            (d.mirror_id >= 0 && (!d.center || !d.out_center)) ||
            (d.n_leaves > 0 && (d.n_dual > 0 || !d.is_minmax || !d.term_start || !d.law_start || !d.law_ids)))
            return PDAQP_INVALID_INPUT;
        auto t = std::make_unique<pdaqp_tree>();
        auto load = [&](pdaqp::Mat &X, const double *x, int rows, int cols) {
            X = pdaqp::Mat(rows, cols);
            std::copy_n(x, X.v.size(), X.v.begin());
        };
        t->nth = nth; t->n_out = nz; t->n_dual = d.n_dual;
        if (!t->params.set(d.n_parameters, d.free_ids, d.fixed_values, nth)) return PDAQP_INVALID_INPUT;
        load(t->halfplanes, d.halfplanes, nth + 1, nh);
        load(t->feedbacks, d.feedbacks, nth + 1, nz * nf);
        if (d.n_dual > 0) load(t->duals, d.duals, nth + 1, d.n_dual * nf);
        if (d.clipping) load(t->clipping, d.clipping, nz, 2);
        t->hp_list.assign(d.hp_list, d.hp_list + N);
        t->children.assign(d.children, d.children + 2 * size_t(N));
        t->mirror_id = std::max(d.mirror_id, -1);
        if (d.mirror_id >= 0) {
            t->center.assign(d.center, d.center + nth);
            t->out_center.assign(d.out_center, d.out_center + nz);
        }
        // The nodes should be reachable from the root without any cycles. Also computes the depth
        for (int h : t->hp_list) if (h < 0 || h >= nh) return PDAQP_INVALID_INPUT;
        std::vector<int> n_parents(N, 0), level(N, 0), queue;
        for (int c : t->children) {
            if (c < 0 || c >= N + n_leaves) return PDAQP_INVALID_INPUT;
            if (c < N) n_parents[c]++;
        }
        if (N > 0 && n_parents[0] == 0) queue.push_back(0);
        for (size_t k = 0; k < queue.size(); k++) {
            const int i = queue[k];
            t->depth = std::max(t->depth, level[i] + 1);
            for (int c : {t->children[2 * size_t(i)], t->children[2 * size_t(i) + 1]}) {
                if (c >= N) continue;
                level[c] = std::max(level[c], level[i] + 1);
                if (--n_parents[c] == 0) queue.push_back(c);
            }
        }
        if (int(queue.size()) != N) return PDAQP_INVALID_INPUT;
        t->hp_laws.assign(2 * size_t(nh), -1);
        t->hp_amps.assign(nh, INFINITY);
        if (d.hp_laws && d.hp_amps) {
            std::copy_n(d.hp_laws, 2 * size_t(nh), t->hp_laws.begin());
            std::copy_n(d.hp_amps, nh, t->hp_amps.begin());
            pdaqp::remove_invalid_laws(*t);
        }
        // Lattice expressions
        for (int i = 0; i < d.n_leaves; i++) {
            pdaqp::Leaf leaf(nz);
            for (int k = 0; k < nz; k++) {
                const int e = i * nz + k;
                leaf[k].is_minmax = d.is_minmax[e] != 0;
                if (d.term_start[0] != 0 || d.law_start[0] != 0 || d.term_start[e + 1] <= d.term_start[e]) return PDAQP_INVALID_INPUT;
                for (int j = d.term_start[e]; j < d.term_start[e + 1]; j++) {
                    if (d.law_start[j + 1] <= d.law_start[j]) return PDAQP_INVALID_INPUT;
                    leaf[k].terms.emplace_back(d.law_ids + d.law_start[j], d.law_ids + d.law_start[j + 1]);
                }
                const std::vector<int> ids = leaf[k].laws();
                size_t n = 0;
                for (const auto &term : leaf[k].terms) n = std::max(n, term.size());
                if (ids.front() < 0 || ids.back() >= nf || ids.size() > 16 || n > ids.size() || leaf[k].terms.size() > 255)
                    return PDAQP_INVALID_INPUT;
            }
            t->leaves.push_back(std::move(leaf));
        }
        t->finalize();
        *tree = t.release();
        return PDAQP_SOLVED;
    });
}
void pdaqp_get_tree(const pdaqp_tree *t, pdaqp_tree_data *d) {
    *d = {t->nth, t->n_out, t->halfplanes.c, t->n_feedbacks(), int(t->hp_list.size()), t->depth,
          t->halfplanes.v.data(), t->feedbacks.v.data(), t->hp_list.data(), t->children.data(),
          data_or_null(t->clipping.v), t->mirror_id, data_or_null(t->center), data_or_null(t->out_center),
          t->n_dual, data_or_null(t->duals.v), t->hp_laws.data(), t->hp_amps.data(),
          t->params.n, data_or_null(t->params.free_ids), data_or_null(t->params.fixed), int(t->leaves.size()),
          data_or_null(t->is_minmax), data_or_null(t->term_start), data_or_null(t->law_start), data_or_null(t->law_ids),
          t->worst_case_rows};
}
} // extern "C"

// The value of a'th, where th is mirrored if needed, and fixed parameters are ignored
struct Parameter {
    const pdaqp_tree *t;
    const double *th;
    bool mirrored;
    Parameter(const pdaqp_tree *t, const double *th)
        : t(t), th(th), mirrored(t->mirror_id >= 0 && get(t->mirror_id) < t->center[t->mirror_id]) {}
    double get(int l) const { return th[t->params.free_ids.empty() ? l : t->params.free_ids[l]]; }
    double value(const double *a) const {
        if (!mirrored && t->params.free_ids.empty()) return pdaqp::dot(a, th, t->nth);
        double s = 0;
        for (int l = 0; l < t->nth; l++) s += a[l] * (mirrored ? 2 * t->center[l] - get(l) : get(l));
        return s;
    }
    int leaf() const {
        const int N = int(t->hp_list.size());
        int id = 0;
        while (id < N) {
            const double *a = t->halfplanes.col(t->hp_list[id]);
            id = t->children[2 * size_t(id) + (value(a) <= a[t->nth])];
        }
        return id - N;
    }
};

extern "C" {
void pdaqp_evaluate_tree(const pdaqp_tree *t, const double *th, double *z) {
    const Parameter p(t, th);
    const int id = p.leaf();
    for (int k = 0; k < t->n_out; k++) {
        auto law = [&](int j) {
            const double *f = t->feedbacks.col(j * t->n_out + k);
            return p.value(f) + f[t->nth];
        };
        z[k] = t->leaves.empty() ? law(id) : t->leaves[id][k].evaluate(law);
        if (!t->clipping.v.empty()) z[k] = std::min(std::max(z[k], t->clipping(k, 0)), t->clipping(k, 1));
        if (p.mirrored) z[k] = 2 * t->out_center[k] - z[k];
    }
}
void pdaqp_evaluate_tree_dual(const pdaqp_tree *t, const double *th, double *lam) {
    if (t->n_dual == 0) return;
    const Parameter p(t, th);
    const int id = p.leaf();
    for (int k = 0; k < t->n_dual; k++) {
        const double *f = t->duals.col(id * t->n_dual + k);
        lam[k] = p.value(f) + f[t->nth];
    }
}
pdaqp_status pdaqp_certify_tree(const pdaqp_tree *tree, const pdaqp_solution *sol, double eps, double tol, int num_threads,
                                pdaqp_certificate *cert, double *th, double *center) {
    if (!tree || !sol || !cert || tree->nth != sol->prob.nth ||
        tree->params.free_ids != sol->params.free_ids || tree->n_out != int(sol->prob.out.size()) || !(eps >= 0))
        return PDAQP_INVALID_INPUT;
    return guarded([&] {
        pdaqp::Vec th0(tree->nth, 0.0), center0(tree->nth, 0.0);
        pdaqp::certify_tree(*tree, *sol, eps, tol, pdaqp::thread_count(num_threads), *cert, th0.data(), center0.data());
        if (th) tree->params.expand(th0, th);
        if (center) tree->params.expand(center0, center);
        return PDAQP_SOLVED;
    });
}
void pdaqp_default_codegen_options(pdaqp_codegen_options *o) { *o = {"float", nullptr, nullptr, -1, 0, 0, -1}; }
pdaqp_status pdaqp_codegen(const pdaqp_tree *tree, const char *dir, const char *fname, const pdaqp_codegen_options *opts) {
    if (!tree) return PDAQP_INVALID_INPUT;
    return guarded([&] {
        pdaqp_codegen_options o;
        if (opts) o = *opts; else pdaqp_default_codegen_options(&o);
        return pdaqp::codegen(*tree, dir ? dir : "codegen", fname ? fname : "pdaqp", o);
    });
}
void pdaqp_free_tree(pdaqp_tree *tree) { delete tree; }
}
