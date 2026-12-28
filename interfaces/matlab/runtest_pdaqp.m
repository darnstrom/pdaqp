function runtest_pdaqp()
% Test the interface (gives an error if a test fails)

% Example from Bemporad et al. 2002
H = [1.5064 0.4838; 0.4838 1.5258]; f = zeros(2,1); F = [9.6652 5.2115; 7.0732 -7.0879];
A = [1 0; -1 0; 0 1; 0 -1]; b = 2*ones(4,1); B = zeros(4,2);
p = pdaqp(H,f,F,A,b,B,-1.5*ones(2,1),1.5*ones(2,1));
info = p.solve();
assert(strcmp(info.status,'Solved') && info.nCR == 9 && numel(p.CRs) == 9);
example = p;

if(~exist('OCTAVE_VERSION','builtin')) % Plots (Octave might not have any graphics toolkit)
    fig = figure('visible','off');
    p.plot_regions(); assert(numel(findobj(fig,'type','patch')) == 9);
    clf(fig);
    p.plot_solution(1); assert(numel(findobj(fig,'type','patch')) == 9);
    close(fig);
end

rand('seed',1); randn('seed',1); %#ok<RAND>
for k = 1:5 % Random problems: check the KKT conditions
    n = 3; nth = 2; m = 8;
    M = randn(n); H = M*M'+0.1*eye(n); f = randn(n,1); F = randn(n,nth);
    A = randn(m,n); B = 0.2*randn(m,nth); b = rand(m,1)+0.1+2*sum(abs(B),2); % (x = 0 is always feasible)
    lb = -1.5*ones(nth,1); ub = 2*ones(nth,1);
    p = pdaqp(H,f,F,A,b,B,lb,ub);
    p.solve(struct('store_dual',true));
    tree = p.build_tree('dual',true);
    clipped = p.build_tree('clipping',true);
    c = tree.certify(); assert(c.certified && c.max_error < 1e-6);
    c = clipped.certify(); assert(c.certified);
    TH = lb + (ub-lb).*rand(nth,200);
    Z = tree.evaluate(TH); L = tree.evaluate_dual(TH); Zc = clipped.evaluate(TH);
    assert(max(abs(Z(:)-Zc(:))) < 1e-6);
    for j = 1:size(TH,2)
        th = TH(:,j);
        CR = p.CRs(find(arrayfun(@(r) all(r.Ath*th <= r.bth+1e-9),p.CRs),1));
        assert(~isempty(CR));
        x = CR.z*[th;1]; lam = zeros(m,1); lam(CR.AS) = CR.lam*[th;1];
        slack = b+B*th-A*x;
        assert(min(slack) > -1e-6 && min(lam) > -1e-6 && max(abs(slack.*lam)) < 1e-5);
        assert(norm(H*x+f+F*th+A'*lam) < 1e-6);
        assert(norm(x-Z(:,j)) < 1e-6 && norm(lam-L(:,j)) < 1e-5);
    end
    lattice = p.build_tree('lattice',true); % Several laws in each leaf
    c = lattice.certify(1e-4); assert(c.certified);
    Zl = lattice.evaluate(TH); assert(max(abs(Z(:)-Zl(:))) < 1e-4);
    d = lattice.data; N = numel(d.hp_list);
    for j = 1:20
        i = 1; th = TH(:,j);
        while(i <= N), h = d.halfplanes(d.hp_list(i),:); i = d.children(2-(h(1:end-1)*th > h(end)),i); end
        for q = 1:n
            l = d.leaves(i-N,q); s = 1-2*l.is_minmax;
            assert(abs(s*max(cellfun(@(t) min(s*t*[th;1]),l.terms))-Zl(q,j)) < 1e-9);
        end
    end
    i = 1; th = TH(:,1); d = tree.data; N = numel(d.hp_list); % Traverse the nodes
    while(i <= N), h = d.halfplanes(d.hp_list(i),:); i = d.children(2-(h(1:end-1)*th > h(end)),i); end
    assert(norm(d.feedbacks{i-N}*[th;1]-Z(:,1)) < 1e-9);
end

% Equality constraints, outputs, lower bounds, and additional limits on the parameter
b2 = b; b2(2) = 0; B2 = B; B2(2,:) = 0; % (x = 0 is always feasible)
p = pdaqp(H,f,F,A,b2,B2,lb,ub,'eq_inds',2,'out_inds',[3 1]);
info = p.solve();
assert(strcmp(info.status,'Solved') && info.nCR > 0);
assert(all(arrayfun(@(r) any(r.AS == 2),p.CRs)) && size(p.CRs(1).z,1) == 2);
p = pdaqp(H,f,F,[],ones(3,1),zeros(3,nth),lb,ub,'bl',-ones(3,1),'Ath',[1 1],'bth',0.5);
p.solve();
assert(max(p.constraint_ids) == 6);
z = p.build_tree().evaluate([-1;1]); assert(all(abs(z) <= 1+1e-9));
assert(all(arrayfun(@(r) isempty(r.AS) || max(r.AS) <= 6,p.CRs)));

% Fixed parameters
F3 = [F(:,1) randn(n,1) F(:,2)]; B3 = [B(:,1) zeros(m,1) B(:,2)];
p = pdaqp(H,f,F3,A,b,B3,[lb(1);0.7;lb(2)],[ub(1);0.7;ub(2)]); p.solve();
q = pdaqp(H,f+0.7*F3(:,2),F,A,b,B,lb,ub); q.solve();
assert(isequal(p.free_ids(:)',[1 3]) && isequal(q.free_ids(:)',[1 2]) && size(p.CRs(1).Ath,2) == 2);
tree = p.build_tree(); TH3 = [TH(1,:); 0.7*ones(1,size(TH,2)); TH(2,:)];
Z = tree.evaluate(TH3); Zq = q.build_tree().evaluate(TH); assert(max(abs(Z(:)-Zq(:))) < 1e-9);
assert(fails(@() tree.evaluate(TH)) && getfield(tree.certify(),'certified')); %#ok<GFLD>
if(~exist('OCTAVE_VERSION','builtin'))
    fig = figure('visible','off');
    p.plot_solution(1); assert(~isempty(findobj(fig,'type','patch')));
    close(fig);
end

% Generated code
dir = tempname();
assert(example.codegen('dir',dir,'fname','law','float_type','double'));
assert(exist(fullfile(dir,'law.c'),'file') == 2 && exist(fullfile(dir,'law.h'),'file') == 2);
assert(~example.codegen('dir',dir,'max_reals',1));
assert(example.codegen('dir',dir,'fname','law','lattice',true,'reduce_parameters',true));
if(exist('OCTAVE_VERSION','builtin')), confirm_recursive_rmdir(false,'local'); end
rmdir(dir,'s');

% Errors
assert(fails(@() example.solve(struct('not_a_setting',1))));
assert(fails(@() pdaqp(H,f,F,A,b,B(1:2,:),lb,ub)));
assert(fails(@() pdaqp(H,f,F,A,b,B,lb,ub,'eq_inds',9)));
assert(fails(@() example.build_tree('dual',true)));
assert(fails(@() example.build_tree('lattice',true,'max_error',0.1)));
assert(fails(@() example.build_tree('lattice',17)));
assert(fails(@() example.codegen('lattice',true,'store_offset',true)));
info = example.solve(struct('region_limit',1)); assert(strcmp(info.status,'RegionLimitReached'));

% The memory is freed
clear p q example tree clipped lattice CR
if(mislocked('pdaqpmex')), warning('pdaqp:test','Some solutions or trees have not been freed'); end
fprintf('All tests passed\n');
end

function failed = fails(f)
failed = false;
try f(); catch, failed = true; end
end
