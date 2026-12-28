classdef pdaqp < handle
% Multi-parametric quadratic program
%
%    minimize_x  0.5 x'*H*x + (f + F*theta)'*x
%    subject to  A*x <= b + B*theta
%
% for the parameters thmin <= theta <= thmax. If H is nonsymmetric, the affine variational inequality for the mapping
% H*x + f + F*theta is solved instead.
%
%    p = pdaqp(H,f,F,A,b,B,thmin,thmax)
%    p = pdaqp(H,f,F,A,b,B,thmin,thmax,name,value,...), with the following names
%        bounds_table: bounds_table(i) is a constraint that never is active together with constraint i (i if there is none)
%        out_inds: elements in x that are outputs (default: all)
%        eq_inds: constraints that are equality constraints
%        bl: lower bounds, which gives the constraints bl + B*theta <= A*x <= b + B*theta. If A has fewer rows than b, the
%            first constraints are bounds on the first elements in x
%        soft_inds: constraints that can be violated to a quadratic cost (see soft_weight in solve)
%        stage_ids: stage of each constraint. Only affects the solution time, and is often detected automatically
%        Ath, bth: additional limits Ath*theta <= bth
%    info = p.solve(settings);    settings is an optional struct, see pdaqp_options in pdaqp.h
%    tree = p.build_tree(options);
%    p.codegen(options);
%    p.plot_regions(); p.plot_solution(id);
%
% After solve, the solution is p.CRs(i).z*[theta;1] when p.CRs(i).Ath*theta <= p.CRs(i).bth
%
% Parameters with thmin(i) == thmax(i) are fixed, and are eliminated: the critical regions are given in theta(p.free_ids).
% Trees and generated code still use all parameters, but ignore the values of the fixed ones

    properties (SetAccess = protected)
        CRs = [];            % Critical regions
        info = [];           % Information about the solution
        constraint_ids = []; % The original constraint for each constraint that the active sets refer to, where i+numel(b)
                             % is the lower bound of i. (Only for problems with lower bounds or soft constraints)
        free_ids = [];       % The parameters that are not fixed, which are the ones that the critical regions are given in
        solution = [];       % Handle to the solution
    end
    properties (Access = protected)
        problem;
    end

    methods
        function obj = pdaqp(H,f,F,A,b,B,thmin,thmax,varargin)
            names = {'bounds_table','out_inds','eq_inds','bl','soft_inds','stage_ids','Ath','bth'};
            o = pdaqp_options(names,varargin{:});
            [n,nth] = size(F); m = numel(b);
            ms = m - size(A,1);
            if(ms < 0 || (ms > 0 && isempty(o.bl)))
                error('pdaqp:input','A and b should have the same number of rows');
            end
            p = struct('n',n,'m',m,'nth',nth,'ms',ms);
            p.H = pdaqp.reals(H,[n n],'H'); p.f = pdaqp.reals(f(:),[n 1],'f'); p.F = pdaqp.reals(F,[n nth],'F');
            p.A = pdaqp.reals(A,[m-ms n],'A'); p.b = pdaqp.reals(b(:),[m 1],'b'); p.B = pdaqp.reals(B,[m nth],'B');
            p.thmin = pdaqp.reals(thmin(:),[nth 1],'thmin'); p.thmax = pdaqp.reals(thmax(:),[nth 1],'thmax');
            if(~isempty(o.bl)), p.bl = pdaqp.reals(o.bl(:),[m 1],'bl'); end
            if(~isempty(o.bth))
                p.nc = numel(o.bth);
                p.Ath = pdaqp.reals(o.Ath,[p.nc nth],'Ath')'; p.bth = pdaqp.reals(o.bth(:),[p.nc 1],'bth');
            end
            p.is_equality = pdaqp.mask(o.eq_inds,m,'eq_inds');
            p.is_soft = pdaqp.mask(o.soft_inds,m,'soft_inds');
            if(~isempty(o.bounds_table))
                pdaqp.mask(o.bounds_table,m,'bounds_table'); % (checks the indices)
                pdaqp.reals(o.bounds_table(:),[m 1],'bounds_table');
                p.bounds_table = int32(o.bounds_table(:)-1);
            end
            if(~isempty(o.stage_ids))
                p.stage_ids = int32(pdaqp.reals(o.stage_ids(:),[m 1],'stage_ids'));
            end
            if(~isempty(o.out_inds))
                pdaqp.mask(o.out_inds,n,'out_inds');
                p.n_out = numel(o.out_inds); p.out_inds = int32(o.out_inds(:)-1);
            end
            obj.problem = p;
        end

        function info = solve(obj,settings)
        % Compute the critical regions. Some of the settings are region_limit, time_limit, store_dual, lowdim_tol,
        % detect_stages, num_threads, and soft_weight (see pdaqp_options in pdaqp.h)
            if(nargin < 2), settings = struct(); end
            names = {'eps_zero','lowdim_tol','time_limit','region_limit','chunk_size','remove_redundant','store_dual',...
                'postcheck_rank','detect_stages','use_symmetry','num_threads','soft_weight','single_soft'};
            settings = pdaqp_options(names,settings);
            obj.CRs = []; obj.info = []; obj.constraint_ids = []; obj.free_ids = []; obj.solution = [];
            [ptr,obj.info,obj.constraint_ids,obj.free_ids] = pdaqpmex('solve',obj.problem,settings);
            obj.solution = pdaqp_handle(ptr,'free_solution');
            obj.CRs = pdaqpmex('regions',ptr);
            info = obj.info;
        end

        function tree = build_tree(obj,varargin)
        % Form a binary search tree. Options (struct, or names and values):
        %    dual: also include the dual variables (requires the setting store_dual)
        %    clipping: clip the outputs to their limits after the leaf is evaluated, which often gives smaller trees
        %    symmetry: only consider half of the parameters if the solution is symmetric
        %    max_error: allowed error in the outputs
        %    max_reals: upper limit on the number of real numbers
        %    num_threads: number of threads (0: one for each core)
        %    lattice: allow several control laws in a leaf, which are combined with min and max. This often requires
        %             significantly less memory. The value is the largest number of laws for each output (at most 16), or
        %             true (= 16). The outputs can differ from the solution by, approximately, 1e-5, or by the change of the
        %             outputs when the parameters, scaled to [-1,1], are moved by 5e-8. Not together with dual or max_error
        %    max_rows: with lattice, leaves are split if their depth + number of laws exceeds this, to limit the worst-case
        %              evaluation time (default: 20). It might not be reached, see data.worst_case_rows
        % An empty matrix is returned if the tree could not be built
            if(isempty(obj.solution)), error('pdaqp:input','The problem has to be solved first'); end
            options = pdaqp_options(pdaqp.tree_options(),varargin{:});
            if(islogical(options.lattice) && ~isempty(options.lattice)), options.lattice = 16*options.lattice; end
            ptr = pdaqpmex('build_tree',obj.solution.ptr,options);
            if(ptr == 0), tree = []; else, tree = pdaqp_tree(ptr,obj.solution); end
        end

        function success = codegen(obj,varargin)
        % Form a binary search tree and generate C code. See build_tree and pdaqp_tree.codegen for the options.
        % By default, symmetries are used if there are any
            options = pdaqp_options([pdaqp.tree_options(), pdaqp_tree.codegen_options()],varargin{:});
            tree_options = struct(); code_options = struct();
            names = fieldnames(options);
            for i = 1:numel(names)
                if(any(strcmp(names{i},pdaqp.tree_options())))
                    tree_options.(names{i}) = options.(names{i});
                else
                    code_options.(names{i}) = options.(names{i});
                end
            end
            if(isempty(tree_options.symmetry)) % (the offset would be for the feedback of the mirrored parameter)
                tree_options.symmetry = isempty(code_options.store_offset) || ~code_options.store_offset;
            end
            tree = obj.build_tree(tree_options);
            success = ~isempty(tree);
            if(success), tree.codegen(code_options); end
        end

        function plot_regions(obj,varargin)
        % Plot the critical regions for two parameters. Options:
        %    fix_ids: parameters that are fixed (default: all except for the first two with thmin < thmax)
        %    fix_vals: values of the fixed parameters (default: 0)
            obj.plot(0,varargin{:});
        end

        function plot_solution(obj,id,varargin)
        % Plot element id of the solution for two parameters. See plot_regions for the options
            if(nargin < 2), id = 1; end
            obj.plot(id,varargin{:});
        end
    end

    methods (Access = protected)
        function plot(obj,id,varargin)
            if(isempty(obj.CRs)), error('pdaqp:input','There are no regions to plot'); end
            ids = obj.free_ids(:)'; nth = numel(ids);
            o = pdaqp_options({'fix_ids','fix_vals'},varargin{:});
            if(isempty(o.fix_ids)), o.fix_ids = ids(3:end); end
            if(isempty(o.fix_vals)), o.fix_vals = zeros(numel(o.fix_ids),1); end
            [is_fixed,pos] = ismember(ids,o.fix_ids(:)'); % (the regions are given in the parameters ids)
            fixed = find(is_fixed); free = find(~is_fixed); fix_vals = reshape(o.fix_vals(pos(fixed)),[],1);
            if(numel(free) ~= 2), error('pdaqp:input','All parameters except for two should be fixed'); end
            colors = lines(numel(obj.CRs));
            newplot();
            for i = 1:numel(obj.CRs)
                CR = obj.CRs(i);
                V = pdaqp.vertices(CR.Ath(:,free),CR.bth-CR.Ath(:,fixed)*fix_vals);
                if(size(V,2) < 3), continue; end
                if(id == 0)
                    patch(V(1,:),V(2,:),colors(i,:));
                else
                    z = CR.z(id,free)*V + CR.z(id,fixed)*fix_vals + CR.z(id,end);
                    patch(V(1,:),V(2,:),z,colors(i,:));
                end
            end
            xlabel(sprintf('\\theta_%d',ids(free(1)))); ylabel(sprintf('\\theta_%d',ids(free(2))));
            if(id > 0), view(3); zlabel(sprintf('x_%d',id)); grid on; end
        end
    end

    methods (Static, Access = protected)
        function names = tree_options()
            names = {'hp_tol','fb_tol','max_error','max_reals','clipping','symmetry','n_candidates','num_threads','dual', ...
                'lattice','max_rows'};
        end
        function x = reals(x,dims,name)
            if(~isequal(size(x),dims) && ~(isempty(x) && prod(dims) == 0))
                error('pdaqp:input','%s should be %d x %d, but is %d x %d',name,dims(1),dims(2),size(x,1),size(x,2));
            end
            x = full(double(x));
        end
        function x = mask(ids,m,name)
            x = [];
            if(isempty(ids)), return; end
            if(any(ids(:) < 1 | ids(:) > m | ids(:) ~= round(ids(:))))
                error('pdaqp:input','%s should contain integers between 1 and %d',name,m);
            end
            x = zeros(m,1,'int32'); x(ids) = 1;
        end
        function V = vertices(A,b)
        % Vertices of the polygon A*x <= b, sorted by the angle
            nz = sqrt(sum(A.^2,2)) > 1e-10;
            V = zeros(2,0);
            if(any(b(~nz) < -1e-9)), return; end
            A = A(nz,:); b = b(nz);
            for i = 1:numel(b)
                for j = i+1:numel(b)
                    if(abs(det(A([i j],:))) < 1e-10), continue; end
                    v = A([i j],:)\b([i j]);
                    if(all(A*v <= b+1e-9)), V(:,end+1) = v; end %#ok<AGROW>
                end
            end
            if(isempty(V)), return; end
            c = mean(V,2);
            [~,order] = sort(atan2(V(2,:)-c(2),V(1,:)-c(1)));
            V = V(:,order);
        end
    end
end
