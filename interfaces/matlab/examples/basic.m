% The problem in Section 7.1 in Bemporad et al. 2002
H = [1.5064 0.4838; 0.4838 1.5258]; f = zeros(2,1); F = [9.6652 5.2115; 7.0732 -7.0879];
A = [1 0; -1 0; 0 1; 0 -1]; b = 2*ones(4,1); B = zeros(4,2);
thmin = -1.5*ones(2,1); thmax = 1.5*ones(2,1);

mpQP = pdaqp(H,f,F,A,b,B,thmin,thmax);
info = mpQP.solve();
figure; mpQP.plot_regions();
figure; mpQP.plot_solution(1);
mpQP.codegen('dir','codegen','fname','pointlocation');
