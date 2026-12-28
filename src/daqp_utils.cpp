// Wrappers around DAQP
#include "internal.hpp"
#include <cmath>
#include <cstdlib>

namespace pdaqp {

FeasWorkspace::FeasWorkspace(int n, int mmax, double max_radius)
    : A(n, mmax), b(mmax), blower(mmax, -DAQP_INF), sense(mmax, 0) {
    allocate_daqp_workspace(&work, n, 0);
    allocate_daqp_settings(&work);
    work.settings->fval_bound = max_radius; // early termination, since the sets are in a ball
    work.M = A.v.data();
    work.dupper = b.data();
    work.dlower = blower.data();
    work.sense = sense.data();
}
FeasWorkspace::~FeasWorkspace() { free_daqp_workspace(&work); }

bool FeasWorkspace::is_feasible(int m) {
    work.m = m; work.ms = 0;
    const int exitflag = daqp_ldp(&work);
    reset();
    return exitflag == DAQP_EXIT_OPTIMAL;
}

bool FeasWorkspace::is_nonempty(int m) {
    // For thin sets, DAQP can incorrectly report that the set is empty => try different tolerances. If nothing is
    // conclusive, the set is seen as nonempty: this can give superfluous nodes, but not incorrect trees.
    static const double tols[] = {1e-15, 1e-9, 1e-12, 1e-16};
    for (int k = 0; k < 4; k++) {
        if (k > 0) work.settings->sing_tol = tols[k];
        work.m = m; work.ms = 0;
        const int exitflag = daqp_ldp(&work);
        const bool nonempty = exitflag == DAQP_EXIT_OPTIMAL;
        const bool conclusive = nonempty || (exitflag == DAQP_EXIT_INFEASIBLE && is_infeasibility_proven());
        reset();
        if (conclusive) {
            work.settings->sing_tol = tols[0];
            return nonempty;
        }
    }
    work.settings->sing_tol = tols[0];
    return true;
}

// For lam >= 0 (except for the equality), all points in the set satisfy 0 <= b'lam - th'(A lam) <= b'lam + ||A lam||_1, since |th_i| <= 1
bool FeasWorkspace::is_infeasibility_proven(int eq) const {
    double bl = 0, Al = 0;
    auto lam = [&](int k) { return work.WS[k] == eq ? work.lam_star[k] : std::fmax(work.lam_star[k], 0.0); };
    for (int k = 0; k < work.n_active; k++) bl += lam(k) * b[work.WS[k]];
    for (int i = 0; i < A.r; i++) {
        double v = 0;
        for (int k = 0; k < work.n_active; k++) v += lam(k) * A(i, work.WS[k]);
        Al += std::fabs(v);
    }
    return bl + Al < 0;
}

bool set_daqp_settings(DAQPSettings &s, int n, const char *const *names, const double *values) {
    for (int i = 0; i < n; i++) {
        const std::string name = names[i];
#define SETTING(field) if (name == #field) { s.field = decltype(s.field)(values[i]); continue; }
        SETTING(primal_tol) SETTING(dual_tol) SETTING(zero_tol) SETTING(pivot_tol) SETTING(progress_tol)
        SETTING(cycle_tol) SETTING(iter_limit) SETTING(fval_bound) SETTING(eps_prox) SETTING(eta_prox)
        SETTING(rho_soft) SETTING(rel_subopt) SETTING(abs_subopt) SETTING(sing_tol) SETTING(refactor_tol)
        SETTING(time_limit)
#undef SETTING
        return false;
    }
    return true;
}
void set_tree_tolerances(FeasWorkspace &ws) {
    ws.work.settings->sing_tol = 1e-15;
    ws.work.settings->primal_tol = 1e-9; // much smaller than the gap (1e-8) used in the classification
}

Model::Model(const Mat &At_, const Vec &bu_, const Vec &f_, const std::vector<int> &sense_, const Extra &extra)
    : At(At_), f(f_), bu(bu_), bl(extra.bl ? *extra.bl : Vec(bu_.size(), -DAQP_INF)), x(At_.r), lam(bu_.size()), sense(sense_) {
    sense.resize(bu.size(), 0);
    allocate_daqp_settings(&work);
    if (extra.primal_tol > 0) work.settings->primal_tol = extra.primal_tol;
    if (extra.eps_prox > 0) work.settings->eps_prox = extra.eps_prox;
    qp.n = At.r; qp.m = At.c; qp.ms = 0;
    if (extra.H) { H = transpose(*extra.H); qp.H = H.v.data(); }
    qp.problem_type = extra.is_avi;
    qp.f = f.empty() ? nullptr : f.data();
    qp.A = At.v.data();
    qp.bupper = bu.data(); qp.blower = bl.data(); qp.sense = sense.data();
    DAQPSettings *settings = work.settings;
    setup_flag = setup_daqp(&qp, &work, nullptr);
    work.settings = settings; // (removed from the workspace, but not freed, if the setup fails)
}
Model::~Model() {
    if (setup_flag >= 0) {
        free_daqp_ldp(&work);
        free_daqp_workspace(&work);
    } else // (the rest has already been freed by DAQP)
        free(work.settings);
}
void Model::update_sense() { daqp_update_ldp(DAQP_UPDATE_sense, &work, &qp); }
int Model::solve() {
    if (setup_flag < 0) return setup_flag;
    DAQPResult res{};
    res.x = x.data(); res.lam = lam.data();
    daqp_solve(&res, &work);
    return res.exitflag;
}

int solve_lp(const Vec &c, const Mat &At, const Vec &b, Vec &x) {
    Model::Extra extra;
    extra.primal_tol = 1e-9;
    Model lp(At, b, c, {}, extra);
    const int exitflag = lp.solve();
    x = lp.x;
    return exitflag;
}
double largest_ball(const std::vector<Halfplanes> &sets, Vec &x) {
    const int n = sets[0].A->r;
    Mat A(n + 1, 0);
    Vec b, col(n + 1), obj(n + 1, 0.0);
    for (const Halfplanes &s : sets)
        for (int i = 0; i < s.m; i++) {
            std::copy_n(s.A->col(i), n, col.begin());
            col[n] = 1;
            A.append_col(col.data());
            b.push_back((*s.b)[i]);
        }
    std::fill(col.begin(), col.end(), 0.0);
    col[n] = 1; obj[n] = -1;
    A.append_col(col.data());
    b.push_back(1.0);
    return solve_lp(obj, A, b, x) == DAQP_EXIT_OPTIMAL ? x[n] : NAN;
}
} // namespace pdaqp
