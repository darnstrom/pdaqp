/* Uses stages, soft and double-sided constraints, singular and nonsymmetric Hessians, trees with dual variables,
 * certification, and code generation. (Useful together with sanitizers).  Usage: features [dir for generated code] */
#include <pdaqp.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define N 6     /* horizon */
#define M (3*N) /* |u| <= 1 (simple bounds), and |x| <= 3 */
#define CHECK(c) do { if(!(c)){ printf("failed at line %d: %s\n",__LINE__,#c); return 1; } } while(0)

static double dmax(double a, double b){ return a > b ? a : b; }

/* Largest violation of the KKT conditions of Hz+f+F th+A'lam = 0, 0 <= lam _|_ b+B th-Az >= 0 */
static double kkt(const pdaqp_problem *p, const double *th, const double *z, const double *lam){
    double r = 0, v;
    int i,j;
    for(i=0; i<p->n; i++){
        v = p->f ? p->f[i] : 0;
        for(j=0; j<p->n; j++) v += p->H[j*p->n+i]*z[j];
        for(j=0; j<p->nth; j++) v += p->F[j*p->n+i]*th[j];
        for(j=0; j<p->m; j++) v += p->A[i*p->m+j]*lam[j];
        r = dmax(r,fabs(v));
    }
    for(i=0; i<p->m; i++){
        v = p->b[i];
        for(j=0; j<p->nth; j++) v += p->B ? p->B[j*p->m+i]*th[j] : 0;
        for(j=0; j<p->n; j++) v -= p->A[j*p->m+i]*z[j];
        r = dmax(r,fabs(fmin(v,lam[i])));
    }
    return r;
}

/* Solve, build a tree with dual variables, and check the KKT conditions */
static int solve_and_check(const pdaqp_problem *p, double width, const char *name){
    double lb[2] = {-width,-width}, ub[2], th[2], z[8], lam[32], r = 0;
    pdaqp_theta T = {lb,ub,0,NULL,NULL};
    pdaqp_options o;
    pdaqp_tree_options to;
    pdaqp_solution *sol = NULL;
    pdaqp_tree *tree = NULL;
    pdaqp_info info;
    int i;
    ub[0] = ub[1] = width;
    pdaqp_default_options(&o); pdaqp_default_tree_options(&to);
    o.store_dual = 1; to.dual = 1;
    CHECK(pdaqp_solve(p,&T,&o,&sol) == PDAQP_SOLVED);
    CHECK(pdaqp_build_tree(sol,&to,&tree) == PDAQP_SOLVED);
    pdaqp_get_info(sol,&info);
    for(i=0; i<1000; i++){
        th[0] = width*(2.0*rand()/RAND_MAX-1); th[1] = width*(2.0*rand()/RAND_MAX-1);
        pdaqp_evaluate_tree(tree,th,z);
        pdaqp_evaluate_tree_dual(tree,th,lam);
        r = dmax(r,kkt(p,th,z,lam));
    }
    printf("%s: %lld regions, KKT residual %.1e\n",name,info.n_regions,r);
    CHECK(r < 1e-6);
    pdaqp_free_tree(tree); pdaqp_free_solution(sol);
    return 0;
}

static int count_calls(pdaqp_phase phase, long long n_done, long long n_pending, void *data){
    (void)phase; (void)n_done; (void)n_pending;
    return ++*(int*)data >= 1; /* stop directly */
}

int main(int argc, char **argv){
    /* MPC for a double integrator with soft state constraints */
    static double H[N*N], F[N*2], A[2*N*N], b[M], bl[M], B[M*2], G[2*N*N], Phi[2*N*2];
    int soft[M], stages[M], out[1] = {0}, i, j, k, t;
    double lb[2] = {-3,-3}, ub[2] = {3,3}, th[2];
    pdaqp_problem p = {0};
    pdaqp_theta T = {lb,ub,0,NULL,NULL};
    pdaqp_options o;
    pdaqp_tree_options to;
    pdaqp_codegen_options co;
    pdaqp_solution *sol = NULL;
    pdaqp_tree *tree = NULL;
    pdaqp_certificate c;
    pdaqp_info info;
    for(k=0; k<N; k++){ /* x_{k+1} = [1 1;0 1]^(k+1) x_0 + sum_j [1 1;0 1]^(k-j) [0.5;1] u_j */
        Phi[2*k] = 1; Phi[2*N+2*k] = k+1; Phi[2*N+2*k+1] = 1;
        for(j=0; j<=k; j++){ G[j*2*N+2*k] = 0.5+(k-j); G[j*2*N+2*k+1] = 1; }
    }
    for(i=0; i<N; i++){
        for(j=0; j<N; j++){ H[j*N+i] = i==j ? 0.1 : 0; for(t=0; t<2*N; t++) H[j*N+i] += G[i*2*N+t]*G[j*2*N+t]; }
        for(j=0; j<2; j++) for(t=0; t<2*N; t++) F[j*N+i] += G[i*2*N+t]*Phi[j*2*N+t];
    }
    for(i=0; i<2*N*N; i++) A[i] = G[i];
    for(i=0; i<M; i++){
        b[i] = i<N ? 1 : 3; bl[i] = -b[i]; soft[i] = i>=N; stages[i] = i<N ? i+1 : (i-N)/2+1;
        for(j=0; j<2; j++) B[j*M+i] = i<N ? 0 : -Phi[j*2*N+i-N];
    }
    p.n = N; p.m = M; p.nth = 2; p.ms = N;
    p.H = H; p.F = F; p.A = A; p.b = b; p.bl = bl; p.B = B; p.is_soft = soft; p.stage_ids = stages; p.n_out = 1; p.out_inds = out;
    pdaqp_default_options(&o); pdaqp_default_tree_options(&to);
    o.single_soft = 1; o.num_threads = to.num_threads = 4;
    for(k=0; k<2; k++){ /* with and without stages */
        CHECK(pdaqp_solve(&p,&T,&o,&sol) == PDAQP_SOLVED);
        pdaqp_get_info(sol,&info);
        printf("MPC: %lld regions, %lld LPs, used stages: %d\n",info.n_regions,info.n_lps,info.used_stages);
        CHECK(info.used_stages == (k==0));
        CHECK(pdaqp_get_constraint_ids(sol) != NULL);
        CHECK(pdaqp_build_tree(sol,&to,&tree) == PDAQP_SOLVED);
        CHECK(pdaqp_certify_tree(tree,sol,1e-8,1e-5,4,&c,th,NULL) == PDAQP_SOLVED);
        printf("  tree: %lld leaves, largest error %.1e\n",c.n_leaves,c.max_error);
        CHECK(c.certified);
        if(argc > 1){
            pdaqp_default_codegen_options(&co);
            co.compress = k; co.store_transpose = 1;
            CHECK(pdaqp_codegen(tree,argv[1],k ? "mpc_compressed" : "mpc",&co) == PDAQP_SOLVED);
        }
        { /* Create copies of the solution and the tree, and change the feedbacks */
            pdaqp_critical_region *crs = malloc(info.n_regions*sizeof(*crs));
            pdaqp_solution_data sd = {0};
            pdaqp_solution *sol2 = NULL;
            pdaqp_tree *tree2 = NULL;
            pdaqp_tree_data td;
            double *fbs, z1, z2;
            for(i=0; i<info.n_regions; i++) pdaqp_get_region(sol,i,&crs[i]);
            sd.nth = info.nth; sd.n_out = info.n_out; sd.n_constraints = info.n_constraints;
            pdaqp_get_transform(sol,&sd.scaling,&sd.center);
            sd.out_limits = pdaqp_get_output_limits(sol);
            sd.n_regions = info.n_regions; sd.regions = crs;
            CHECK(pdaqp_create_solution(&sd,&sol2) == PDAQP_SOLVED);
            free(crs);
            CHECK(pdaqp_build_tree(sol2,&to,&tree2) == PDAQP_SOLVED);
            CHECK(pdaqp_certify_tree(tree2,sol,1e-8,1e-5,4,&c,NULL,NULL) == PDAQP_SOLVED && c.certified);
            pdaqp_get_tree(tree2,&td);
            fbs = malloc(3*td.n_feedbacks*sizeof(double));
            for(i=0; i<3*td.n_feedbacks; i++) fbs[i] = td.feedbacks[i] + (i%3 == 0);
            td.feedbacks = fbs; td.clipping = NULL;
            pdaqp_free_tree(tree);
            CHECK(pdaqp_create_tree(&td,&tree) == PDAQP_SOLVED);
            free(fbs);
            th[0] = 0.1; th[1] = 0.05;
            pdaqp_evaluate_tree(tree,th,&z1); pdaqp_evaluate_tree(tree2,th,&z2);
            CHECK(fabs(z1-z2-0.1) < 1e-9);
            pdaqp_free_tree(tree2); pdaqp_free_solution(sol2);
        }
        { /* Lattice expressions, and a copy of such a tree with changed feedbacks */
            pdaqp_tree *tree2 = NULL;
            pdaqp_tree_data td;
            double *fbs, z1, z2;
            int n_wrong = 0;
            pdaqp_free_tree(tree); tree = NULL;
            to.lattice = 16; to.clipping = 0; /* (otherwise, a single law is enough) */
            CHECK(pdaqp_build_tree(sol,&to,&tree) == PDAQP_SOLVED);
            CHECK(pdaqp_certify_tree(tree,sol,1e-8,1e-4,4,&c,NULL,NULL) == PDAQP_SOLVED && c.certified);
            pdaqp_get_tree(tree,&td);
            printf("  lattice: %d nodes, %d leaves, worst-case rows %d\n",td.n_nodes,td.n_leaves,td.worst_case_rows);
            CHECK(td.n_leaves > 0 && td.law_start[td.term_start[td.n_leaves]] >= 3*td.n_leaves);
            if(argc > 1){
                pdaqp_default_codegen_options(&co);
                co.compress = k;
                CHECK(pdaqp_codegen(tree,argv[1],k ? "mpc_lattice_compressed" : "mpc_lattice",&co) == PDAQP_SOLVED);
                co.store_offset = 1;
                CHECK(pdaqp_codegen(tree,argv[1],"invalid",&co) == PDAQP_INVALID_INPUT);
            }
            fbs = malloc(3*td.n_feedbacks*sizeof(double));
            for(i=0; i<3*td.n_feedbacks; i++) fbs[i] = td.feedbacks[i] + (i%3 == 0);
            td.feedbacks = fbs;
            CHECK(pdaqp_create_tree(&td,&tree2) == PDAQP_SOLVED);
            free(fbs);
            for(i=0; i<100; i++){
                th[0] = 0.4*(i%10)-1.9; th[1] = 0.2*(i/10)-0.9;
                pdaqp_evaluate_tree(tree,th,&z1); pdaqp_evaluate_tree(tree2,th,&z2);
                n_wrong += fabs(z2-z1-th[0]) > 1e-9;
            }
            CHECK(n_wrong == 0);
            pdaqp_free_tree(tree2);
            pdaqp_default_tree_options(&to); to.num_threads = 4;
        }
        pdaqp_free_tree(tree); pdaqp_free_solution(sol);
        p.stage_ids = NULL; o.detect_stages = 0;
    }

    { /* The callback stops the computations (if these take longer than 50 ms) */
        int n_calls = 0;
        for(k=0; k<2; k++){
            o.callback = to.callback = count_calls; o.callback_data = to.callback_data = &n_calls;
            p.stage_ids = k ? stages : NULL;
            i = pdaqp_solve(&p,&T,&o,&sol);
            CHECK(i == (n_calls > 0 ? PDAQP_INTERRUPTED : PDAQP_SOLVED) && sol);
            printf("Callback: %d calls, status %d\n",n_calls,i);
            pdaqp_free_solution(sol);
            n_calls = 0;
        }
    }

    { /* LP, singular QP, and variational inequality, with |z_i-th_i| <= 1 and |z_1+z_2| <= 1.5 */
        double H0[4] = {0,0,0,0}, H1[4] = {1,1,1,1}, H2[4] = {1,-2,2,1}, f[2] = {1,0.3}, F2[4] = {0.5,1,0.2,-1};
        double A2[12] = {1,0,-1,0,1,-1, 0,1,0,-1,1,-1}, b2[6] = {1,1,1,1,1.5,1.5}, B2[12] = {1,0,-1,0,0,0, 0,1,0,-1,0,0};
        pdaqp_problem q = {0};
        q.n = 2; q.m = 6; q.nth = 2; q.f = f; q.F = F2; q.A = A2; q.b = b2; q.B = B2;
        q.H = H0; if(solve_and_check(&q,0.7,"LP")) return 1;
        q.H = H1; if(solve_and_check(&q,0.7,"Singular QP")) return 1;
        q.H = H2; if(solve_and_check(&q,0.7,"Variational inequality")) return 1;
    }
    return 0;
}
