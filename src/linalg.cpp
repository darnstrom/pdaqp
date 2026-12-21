// Linear algebra for small dense matrices
#include "internal.hpp"
#include <numeric>

namespace pdaqp {
double norm2(const double *a, int n) { return std::sqrt(dot(a, a, n)); }

bool cholesky(double *S, int n) {
    for (int j = 0; j < n; j++) {
        double *sj = S + size_t(j) * n;
        for (int i = 0; i < j; i++) {
            const double *si = S + size_t(i) * n;
            sj[i] = (sj[i] - dot(si, sj, i)) / si[i];
        }
        const double piv = sj[j] - dot(sj, sj, j);
        if (!(piv > 0)) return false;
        sj[j] = std::sqrt(piv);
    }
    return true;
}
bool cholesky_nonsingular(double *S, int n) {
    Vec diag(n), e(n);
    for (int j = 0; j < n; j++) diag[j] = S[size_t(j) * n + j];
    if (!cholesky(S, n)) return false;
    // Let D be diagonal such that DSD has ones on the diagonal. Then lambda_min(DSD) >= 1/trace((DSD)^-1) = 1/||(UD)^-1||^2,
    // which is within a factor n of the bound. (The pivots can be much larger than lambda_min)
    double tr_inv = 0;
    for (int k = 0; k < n; k++) { // e = U\e_k
        std::fill(e.begin(), e.end(), 0.0);
        e[k] = 1;
        for (int i = k; i >= 0; i--) {
            e[i] /= S[size_t(i) * n + i];
            for (int l = 0; l < i; l++) e[l] -= S[size_t(i) * n + l] * e[i];
            tr_inv += e[i] * e[i] * diag[i];
        }
    }
    return tr_inv < 1e13;
}
void solve_Ut(const Mat &U, double *x) {
    for (int i = 0; i < U.c; i++) x[i] = (x[i] - dot(U.col(i), x, i)) / U(i, i);
}
void solve_U(const Mat &U, double *x) {
    for (int i = U.c - 1; i >= 0; i--) {
        x[i] /= U(i, i);
        for (int k = 0; k < i; k++) x[k] -= U(k, i) * x[i];
    }
}
double solve_lu(Mat &A, Mat &X) {
    const int n = A.r;
    double det = 1, scale = 0;
    for (double a : A.v) scale = std::max(scale, std::fabs(a));
    for (int k = 0; k < n; k++) {
        int piv = k;
        for (int i = k + 1; i < n; i++) if (std::fabs(A(i, k)) > std::fabs(A(piv, k))) piv = i;
        if (!(std::fabs(A(piv, k)) > 1e-15 * scale)) return 0;
        if (piv != k) {
            for (int j = 0; j < n; j++) std::swap(A(k, j), A(piv, j));
            for (int j = 0; j < X.c; j++) std::swap(X(k, j), X(piv, j));
            det = -det;
        }
        det *= A(k, k);
        for (int i = k + 1; i < n; i++) {
            const double l = A(i, k) / A(k, k);
            if (l == 0) continue;
            for (int j = k + 1; j < n; j++) A(i, j) -= l * A(k, j);
            for (int j = 0; j < X.c; j++) X(i, j) -= l * X(k, j);
        }
    }
    for (int j = 0; j < X.c; j++) solve_U(A, X.col(j));
    return det;
}
Mat transpose(const Mat &A) {
    Mat B(A.c, A.r);
    for (int j = 0; j < A.c; j++) for (int i = 0; i < A.r; i++) B(j, i) = A(i, j);
    return B;
}
Mat multiply(const Mat &A, const Mat &B) {
    Mat C(A.r, B.c);
    for (int j = 0; j < B.c; j++)
        for (int k = 0; k < A.c; k++) {
            const double b = B(k, j), *a = A.col(k);
            if (b == 0) continue;
            double *c = C.col(j);
            for (int i = 0; i < A.r; i++) c[i] += b * a[i];
        }
    return C;
}
// One-sided Jacobi: rotate the columns of A until they are orthogonal
void svd(const Mat &A, Mat &U, Vec &s, Mat &V) {
    const int m = A.r, n = A.c;
    Mat W = A, X(n, n);
    for (int i = 0; i < n; i++) X(i, i) = 1;
    double fro = 0;
    for (double a : A.v) fro += a * a;
    bool converged = false;
    for (int sweep = 0; sweep < 60 && !converged; sweep++) {
        converged = true;
        for (int q = 1; q < n; q++)
            for (int p = 0; p < q; p++) {
                double *wp = W.col(p), *wq = W.col(q);
                const double a = dot(wp, wp, m), b = dot(wq, wq, m), c = dot(wp, wq, m);
                if (std::fabs(c) <= 1e-15 * std::sqrt(a * b) || std::fabs(c) <= 1e-34 * fro) continue;
                converged = false;
                const double z = (b - a) / (2 * c), t = (z >= 0 ? 1 : -1) / (std::fabs(z) + std::sqrt(1 + z * z));
                const double cs = 1 / std::sqrt(1 + t * t), sn = cs * t;
                auto rotate = [&](double *x, double *y, int len) {
                    for (int i = 0; i < len; i++) {
                        const double xi = x[i], yi = y[i];
                        x[i] = cs * xi - sn * yi; y[i] = sn * xi + cs * yi;
                    }
                };
                rotate(wp, wq, m);
                rotate(X.col(p), X.col(q), n);
            }
    }
    Vec norms(n);
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    for (int j = 0; j < n; j++) norms[j] = norm2(W.col(j), m);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return norms[a] > norms[b]; });
    U = Mat(m, n); V = Mat(n, n); s.resize(n);
    for (int k = 0; k < n; k++) {
        const int j = order[k];
        s[k] = norms[j];
        std::copy_n(X.col(j), n, V.col(k));
        for (int i = 0; i < m && s[k] > 0; i++) U(i, k) = W(i, j) / s[k];
    }
}
int matrix_rank(const Mat &A) {
    if (A.v.empty()) return 0;
    Mat U, V;
    Vec s;
    svd(A, U, s, V);
    const double tol = std::min(A.r, A.c) * 2.220446049250313e-16 * s[0];
    return int(std::count_if(s.begin(), s.end(), [&](double x) { return x > tol; }));
}
void full_qr(const Mat &A, Mat &Q, Mat &R) { // Householder
    const int n = A.r, k = A.c;
    Mat W = A;
    Q = Mat(n, n);
    for (int i = 0; i < n; i++) Q(i, i) = 1;
    Vec v(n);
    for (int j = 0; j < std::min(n, k); j++) {
        const double nrm = norm2(W.col(j) + j, n - j);
        if (nrm == 0) continue;
        for (int i = j; i < n; i++) v[i] = W(i, j);
        v[j] += v[j] >= 0 ? nrm : -nrm;
        const double vv = dot(&v[j], &v[j], n - j);
        for (int l = j; l < k; l++) {
            const double t = 2 * dot(&v[j], W.col(l) + j, n - j) / vv;
            for (int i = j; i < n; i++) W(i, l) -= t * v[i];
        }
        for (int i = 0; i < n; i++) { // Q <- Q (I - 2vv'/v'v)
            double t = 0;
            for (int l = j; l < n; l++) t += Q(i, l) * v[l];
            t *= 2 / vv;
            for (int l = j; l < n; l++) Q(i, l) -= t * v[l];
        }
    }
    R = Mat(k, k);
    for (int j = 0; j < k; j++) for (int i = 0; i <= j; i++) R(i, j) = W(i, j);
}
} // namespace pdaqp
