// Tests of candidate active sets, and extraction of the corresponding critical regions
#include "internal.hpp"

namespace pdaqp {

Explorer::Explorer(const Problem &p, const Theta &T, const pdaqp_options &o)
    : p(p), o(o), m(p.m), nth(p.nth), m0(2 * nth + T.A.c), ws(nth, m0 + m, nth / 2.0), norms(m) {
    for (int i = 0; i < nth; i++) {
        ws.A(i, i) = 1; ws.b[i] = 1;
        ws.A(i, nth + i) = -1; ws.b[nth + i] = 1;
    }
    std::copy(T.A.v.begin(), T.A.v.end(), ws.A.col(2 * nth));
    std::copy(T.b.begin(), T.b.end(), ws.b.begin() + 2 * nth);
    set_daqp_settings(*ws.work.settings, o.n_daqp_settings, o.daqp_setting_names, o.daqp_setting_values);
}

// The multipliers as halfplanes -lam(th) <= 0
Explorer::Status Explorer::compute_multipliers() {
    if (p.kind == Kind::QP) return compute_multipliers_qp();
    const int na = int(AS.size());
    U.resize(size_t(na) * na);
    if (p.kind == Kind::LDP) { // K = U'U
        for (int j = 0; j < na; j++) {
            const double *kj = p.K.col(AS[j]);
            for (int i = 0; i <= j; i++) U[size_t(j) * na + i] = kj[AS[i]];
        }
        if (!cholesky(U.data(), na)) return Status::Up; // LICQ is violated
        for (int i = 0; i < na; i++) if (U[size_t(i) * na + i] < 1e-7) return Status::Up;
    } else { // K = LU, where U has a unit diagonal and L is stored in the lower part
        auto u = [&](int i, int j) -> double & { return U[size_t(j) * na + i]; };
        for (int j = 0; j < na; j++) for (int i = 0; i < na; i++) u(i, j) = p.K(AS[i], AS[j]);
        for (int k = 0; k < na; k++) {
            if (!(std::fabs(u(k, k)) > 1e-14 * std::fabs(p.K(AS[k], AS[k])))) return Status::Up;
            for (int j = k + 1; j < na; j++) {
                u(k, j) /= u(k, k);
                for (int i = k + 1; i < na; i++) u(i, j) -= u(i, k) * u(k, j);
            }
        }
    }
    double *L = ws.A.col(m0), *l = ws.b.data() + m0;
    for (int j = 0; j < na; j++) {
        std::copy_n(p.d.col(AS[j]), nth, L + size_t(j) * nth);
        l[j] = -p.d(nth, AS[j]);
    }
    auto axpy = [&](int j, int k, double a) { // column j -= a * column k
        double *lj = L + size_t(j) * nth;
        const double *lk = L + size_t(k) * nth;
        for (int i = 0; i < nth; i++) lj[i] -= a * lk[i];
        l[j] -= a * l[k];
    };
    auto scale = [&](int j) {
        const double s = 1 / U[size_t(j) * na + j];
        for (int i = 0; i < nth; i++) L[size_t(j) * nth + i] *= s;
        l[j] *= s;
    };
    const bool is_ldp = p.kind == Kind::LDP;
    for (int j = 0; j < na; j++) { // X <- X/U
        for (int k = 0; k < j; k++) axpy(j, k, U[size_t(j) * na + k]);
        if (is_ldp) scale(j);
    }
    for (int j = na - 1; j >= 0; j--) { // X <- X/L (L = U' for LDP)
        scale(j);
        for (int k = 0; k < j; k++) axpy(k, j, is_ldp ? U[size_t(j) * na + k] : U[size_t(k) * na + j]);
    }
    return Status::Ok;
}

// Null-space method for singular H
Explorer::Status Explorer::compute_multipliers_qp() {
    const int na = int(AS.size()), n = p.n, nz = n - na;
    if (na < p.rank_deficiency) return Status::Down;
    Mat At(n, na), Q, R;
    for (int k = 0; k < na; k++) std::copy_n(p.Mt.col(AS[k]), n, At.col(k));
    full_qr(At, Q, R); // A' = [Y Z][R; 0]
    for (int k = 0; k < na; k++) if (!(std::fabs(R(k, k)) >= 1e-12)) return Status::Up; // LICQ is violated
    Mat Y(n, na), Z(n, nz);
    std::copy_n(Q.v.begin(), Y.v.size(), Y.v.begin());
    std::copy(Q.v.begin() + Y.v.size(), Q.v.end(), Z.v.begin());
    const Mat HZ = multiply(p.H, Z);
    Mat Hr = multiply(transpose(Z), HZ);
    if (!cholesky_nonsingular(Hr.v.data(), nz)) return Status::Down;

    // x' = xy'Y' + xz'Z', stored such that x(:,l) is the coefficient for parameter l
    Mat xt(n, nth + 1), lam(na, nth + 1);
    Vec xy(na), g(n), xz(nz);
    for (int l = 0; l <= nth; l++) {
        for (int k = 0; k < na; k++) xy[k] = p.d(l, AS[k]);
        solve_Ut(R, xy.data());
        double *xl = xt.col(l);
        for (int k = 0; k < na; k++) for (int i = 0; i < n; i++) xl[i] += Y(i, k) * xy[k];
        for (int i = 0; i < n; i++) g[i] = dot(p.H.col(i), xl, n) + p.F(l, i);
        for (int k = 0; k < nz; k++) xz[k] = -dot(Z.col(k), g.data(), n);
        solve_Ut(Hr, xz.data());
        solve_U(Hr, xz.data());
        for (int k = 0; k < nz; k++) for (int i = 0; i < n; i++) xl[i] += Z(i, k) * xz[k];
        for (int i = 0; i < n; i++) g[i] = dot(p.H.col(i), xl, n) + p.F(l, i);
        for (int k = 0; k < na; k++) lam(k, l) = dot(Y.col(k), g.data(), n);
        solve_U(R, lam.col(l)); // (the multipliers are -lam)
    }
    for (int k = 0; k < na; k++) {
        for (int l = 0; l < nth; l++) ws.A(l, m0 + k) = lam(k, l);
        ws.b[m0 + k] = -lam(k, nth);
    }
    x = transpose(xt);
    return Status::Ok;
}

// The slack of constraint IS[k] as a halfplane
void Explorer::compute_slack(int k) {
    const int na = int(AS.size()), i = m0 + na + k;
    double *a = ws.A.col(i), b;
    const double *di = p.d.col(IS[k]);
    for (int l = 0; l < nth; l++) a[l] = -di[l];
    b = di[nth];
    if (p.kind == Kind::QP) {
        const double *mi = p.Mt.col(IS[k]);
        for (int j = 0; j < p.n; j++) {
            if (mi[j] == 0) continue;
            for (int l = 0; l < nth; l++) a[l] += mi[j] * x(l, j);
            b -= mi[j] * x(nth, j);
        }
    } else {
        const double *ki = p.K.col(IS[k]);
        for (int j = 0; j < na; j++) {
            const double kij = ki[AS[j]], *lj = ws.A.col(m0 + j);
            for (int l = 0; l < nth; l++) a[l] += kij * lj[l];
            b += kij * ws.b[m0 + j];
        }
    }
    ws.b[i] = b;
}

// Normalize halfplane i. Returns false if it is trivially infeasible
bool Explorer::normalize(int i, double &norm_factor) {
    double *a = ws.A.col(i);
    norm_factor = norm2(a, nth);
    if (norm_factor > o.eps_zero) {
        for (int l = 0; l < nth; l++) a[l] /= norm_factor;
        ws.b[i] /= norm_factor;
        ws.sense[i] = 0;
        return true;
    }
    ws.sense[i] = DAQP_IMMUTABLE;
    return !(ws.b[i] < -o.eps_zero);
}

Explorer::Outcome Explorer::test() {
    const int na = int(AS.size()), ni = int(IS.size());
    const Outcome discard{false, false, false};
    if (na > p.n) return {true, false, false}; // LICQ trivially violated
    const Status status = compute_multipliers();
    if (status != Status::Ok) return {status == Status::Up, status == Status::Down, false};
    for (int k = 0; k < na; k++)
        if (!p.is_equality[AS[k]] && is_box_infeasible(ws.A.col(m0 + k), ws.b[m0 + k], nth)) return discard;
    // Slacks (computed one at a time, since most candidates are discarded by one of them)
    for (int k = 0; k < ni; k++) {
        compute_slack(k);
        if (is_box_infeasible(ws.A.col(m0 + na + k), ws.b[m0 + na + k], nth)) return discard;
    }
    std::fill(ws.sense.begin(), ws.sense.end(), 0);
    double s;
    for (int k = 0; k < na; k++) {
        norms[k] = 1.0;
        if (p.is_equality[AS[k]]) { ws.sense[m0 + k] = DAQP_IMMUTABLE; continue; }
        if (!normalize(m0 + k, s)) return discard;
        if (s > o.eps_zero) norms[k] = s; // (constant multipliers are not normalized)
    }
    for (int k = 0; k < ni; k++) if (!normalize(m0 + na + k, s)) return discard;
    n_lps++;
    if (!ws.is_feasible(m0 + m)) return discard;
    const bool optimal = extract_region();
    return {true, na <= p.n, optimal};
}

// Is K(AS,AS) numerically rank deficient?
bool Explorer::is_low_rank() const {
    const int na = int(AS.size());
    if (na == 0 || p.kind == Kind::QP) return false;
    if (p.kind == Kind::LDP) {
        // Sufficient condition for full rank: lambda_min >= 1/trace(K^-1) = 1/||U^-1||^2, and lambda_max <= trace(K)
        double tr = 0, tr_inv = 0;
        Vec e(na);
        for (int k = 0; k < na; k++) {
            tr += p.K(AS[k], AS[k]);
            std::fill(e.begin(), e.end(), 0.0);
            e[k] = 1;
            for (int i = k; i >= 0; i--) {
                e[i] /= U[size_t(i) * na + i];
                for (int l = 0; l < i; l++) e[l] -= U[size_t(i) * na + l] * e[i];
                tr_inv += e[i] * e[i];
            }
        }
        if (1 / tr_inv > 10 * na * 2.2e-16 * tr) return false;
    }
    Mat S(na, na);
    for (int j = 0; j < na; j++) for (int i = 0; i < na; i++) S(i, j) = p.K(AS[i], AS[j]);
    return matrix_rank(S) < na;
}

bool Explorer::extract_region() {
    const int na = int(AS.size()), mt = m0 + m, nz = int(p.out.size());
    if (o.postcheck_rank && is_low_rank()) return false;
    Region cr;
    cr.th.assign(ws.point(), ws.point() + nth);
    if (o.lowdim_tol > 0) { // Shrink the region
        const double offset = o.lowdim_tol + 1e-6; // + 1e-6 to account for the tolerance in DAQP
        for (int i = 0; i < mt; i++) ws.b[i] -= offset;
        const bool feasible = ws.is_feasible(mt);
        for (int i = 0; i < mt; i++) ws.b[i] += offset;
        if (!feasible) return false;
    }
    cr.AS = AS;
    if (!store_regions) { regions.push_back(std::move(cr)); return true; }
    // Solution (before the redundancy removal, which modifies the workspace)
    cr.lam = Mat(nth + 1, na);
    for (int k = 0; k < na; k++) {
        for (int l = 0; l < nth; l++) cr.lam(l, k) = ws.A(l, m0 + k) * norms[k];
        cr.lam(nth, k) = -ws.b[m0 + k] * norms[k];
    }
    if (p.kind == Kind::QP) {
        cr.z = Mat(nth + 1, nz);
        for (int j = 0; j < nz; j++) std::copy_n(x.col(p.out[j]), nth + 1, cr.z.col(j));
    } else {
        cr.z = p.HinvF;
        for (int j = 0; j < nz; j++)
            for (int k = 0; k < na; k++) {
                const double a = p.HinvAt(j, AS[k]);
                for (int l = 0; l <= nth; l++) cr.z(l, j) += a * cr.lam(l, k);
            }
    }
    if (o.store_dual) {
        for (int k = 0; k < na; k++)
            for (int l = 0; l <= nth; l++) cr.lam(l, k) /= -p.norm_factors[AS[k]];
    } else cr.lam = Mat();
    if (o.remove_redundant) find_redundant(mt);
    else { // (constant halfplanes, and the multipliers of equality constraints, do not limit the region)
        is_redundant.resize(mt);
        for (int i = 0; i < mt; i++) is_redundant[i] = ws.sense[i] == DAQP_IMMUTABLE;
    }
    const int nc = int(std::count(is_redundant.begin(), is_redundant.end(), 0));
    cr.A.r = nth; cr.A.v.reserve(size_t(nc) * nth); cr.b.reserve(nc);
    for (int i = 0; i < mt; i++) {
        if (is_redundant[i]) continue;
        cr.A.append_col(ws.A.col(i));
        cr.b.push_back(ws.b[i]);
    }
    regions.push_back(std::move(cr));
    return true;
}

// (as minrep in PolyDAQP.jl)
void Explorer::find_redundant(int mt) {
    DAQPWorkspace *w = &ws.work;
    const double sing_tol = w->settings->sing_tol;
    is_redundant.assign(mt, -1);
    for (int i = 0; i < mt; i++) if (ws.sense[i] == DAQP_IMMUTABLE) is_redundant[i] = 1;
    for (int i = 0; i < mt; i++) {
        if (is_redundant[i] != -1) continue;
        ws.sense[i] = DAQP_ACTIVE + DAQP_IMMUTABLE;
        // DAQP can incorrectly report infeasibility for thin regions => only remove halfplanes if it is proven, and try
        // again with a lower tolerance if it is not
        int exitflag;
        bool proven = false;
        for (double tol : {sing_tol, std::min(sing_tol, 1e-15)}) {
            reset_daqp_workspace(w);
            w->settings->sing_tol = tol;
            daqp_add_constraint(w, i, 1.0);
            exitflag = daqp_ldp(w);
            proven = exitflag == DAQP_EXIT_INFEASIBLE && ws.is_infeasibility_proven(i);
            if (exitflag != DAQP_EXIT_INFEASIBLE || proven) break;
            daqp_deactivate_constraints(w);
            ws.sense[i] = DAQP_ACTIVE + DAQP_IMMUTABLE;
        }
        w->settings->sing_tol = sing_tol;
        if (proven) {
            is_redundant[i] = 1;
            ws.sense[i] &= ~DAQP_ACTIVE; // remains immutable => ignored henceforth
        } else {
            is_redundant[i] = 0;
            ws.sense[i] &= ~DAQP_IMMUTABLE;
            if (exitflag == DAQP_EXIT_OPTIMAL) // all active constraints are also nonredundant
                for (int k = 0; k < w->n_active; k++) is_redundant[w->WS[k]] = 0;
        }
        daqp_deactivate_constraints(w);
    }
    // Copies
    const double tol = 1e-10;
    for (int i = 0; i < mt; i++) {
        if (is_redundant[i]) continue;
        for (int j = i + 1; j < mt; j++) {
            if (is_redundant[j] || std::fabs(ws.b[i] - ws.b[j]) > tol) continue;
            double d2 = 0;
            for (int l = 0; l < nth; l++) d2 += (ws.A(l, i) - ws.A(l, j)) * (ws.A(l, i) - ws.A(l, j));
            if (std::sqrt(d2) < tol) is_redundant[j] = 1;
        }
    }
    std::fill(ws.sense.begin(), ws.sense.end(), 0);
}
} // namespace pdaqp
