/* Explicit MPC for a double integrator with |u| <= 1 and |x| <= 3: solve, build a tree, and check it with DAQP-free
 * reasoning (the solution in the region that contains the parameter) */
#include "pdaqp.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#ifndef N
#define N 6
#endif
#define M (6*N)
int main(void){
    static double H[N*N], F[N*2], A[M*N], b[M], B[M*2], f[N];
    double G[2*N][N] = {{0}}, P[2*N][2];
    const double Bd[2] = {0.125, 0.5}; /* x+ = [1 0.5; 0 1]x + Bd*u */
    for(int k = 0; k < N; k++){
        P[2*k][0] = 1; P[2*k][1] = 0.5*(k+1); P[2*k+1][0] = 0; P[2*k+1][1] = 1;
        for(int j = 0; j <= k; j++){ G[2*k][j] = Bd[0]+0.5*(k-j)*Bd[1]; G[2*k+1][j] = Bd[1]; }
    }
    for(int i = 0; i < N; i++){
        for(int j = 0; j < N; j++){
            H[j*N+i] = i == j ? 0.1 : 0;
            for(int l = 0; l < 2*N; l++) H[j*N+i] += G[l][i]*G[l][j];
        }
        for(int j = 0; j < 2; j++) for(int l = 0; l < 2*N; l++) F[j*N+i] += G[l][i]*P[l][j];
    }
    for(int s = 0; s < 2; s++){
        const double sgn = s ? -1 : 1;
        for(int i = 0; i < N; i++){ A[i*M+s*3*N+i] = sgn; b[s*3*N+i] = 1; }
        for(int l = 0; l < 2*N; l++){
            const int r = s*3*N+N+l;
            for(int j = 0; j < N; j++) A[j*M+r] = sgn*G[l][j];
            for(int j = 0; j < 2; j++) B[j*M+r] = -sgn*P[l][j];
            b[r] = 3;
        }
    }
    const int out = 0;
    const double lb[2] = {-3,-3}, ub[2] = {3,3};
    pdaqp_problem prob = {N, M, 2, H, f, F, A, b, B, NULL, NULL, 1, &out};
    pdaqp_theta theta = {lb, ub, 0, NULL, NULL};
    pdaqp_solution *sol;
    pdaqp_info info;
    if(pdaqp_solve(&prob, &theta, NULL, &sol) != PDAQP_SOLVED) return 1;
    pdaqp_get_info(sol, &info);
    printf("%lld regions, %lld candidates, %.2e s\n", info.n_regions, info.n_explored, info.total_time);
    const double *scaling, *center;
    pdaqp_get_transform(sol, &scaling, &center);
    for(int sym = 0; sym < 2; sym++) for(int nt = 1; nt <= 8; nt *= 8){
        pdaqp_tree_options opts;
        pdaqp_default_tree_options(&opts);
        opts.num_threads = nt; opts.symmetry = opts.clipping = sym;
        pdaqp_tree *tree;
        pdaqp_tree_data data;
        if(pdaqp_build_tree(sol, &opts, &tree) != PDAQP_SOLVED) return 2;
        pdaqp_get_tree(tree, &data);
        double err = 0;
        int inside = 0;
        for(int k = 0; k < 5000; k++){
            const double th[2] = {6.0*rand()/RAND_MAX-3, 6.0*rand()/RAND_MAX-3};
            const double x[2] = {scaling[0]*(th[0]-center[0]), scaling[1]*(th[1]-center[1])};
            pdaqp_critical_region cr;
            for(int i = 0; pdaqp_get_region(sol, i, &cr); i++){
                int in = 1;
                for(int j = 0; j < cr.nc && in; j++) in = cr.A[2*j]*x[0]+cr.A[2*j+1]*x[1] <= cr.b[j];
                if(!in) continue;
                double z;
                pdaqp_evaluate_tree(tree, th, &z);
                err = fmax(err, fabs(z-(cr.Z[0]*x[0]+cr.Z[1]*x[1]+cr.Z[2])));
                inside++;
                break;
            }
        }
        printf("tree (symmetry=clipping=%d, %d threads): %d nodes, depth %d, max error %.1e in %d points\n",
               sym, nt, data.n_nodes, data.depth, err, inside);
        pdaqp_free_tree(tree);
        if(err > 1e-6 || inside == 0) return 3;
    }
    pdaqp_free_solution(sol);
    return 0;
}
