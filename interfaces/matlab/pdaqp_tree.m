classdef pdaqp_tree < handle
% Binary search tree, which is created with pdaqp.build_tree
%
%    z = tree.evaluate(theta)          (theta can have several columns)
%    lambda = tree.evaluate_dual(theta)
%    c = tree.certify()
%    tree.codegen('dir','codegen','fname','pdaqp')

    properties (SetAccess = protected)
        % Struct with the tree. Node i is an internal node if i <= numel(hp_list), with the halfplane h =
        % halfplanes(hp_list(i),:). The next node is children(1,i) if h(1:end-1)*theta > h(end), and children(2,i) otherwise.
        % Other nodes are leaves with the solution feedbacks{i-numel(hp_list)}*[theta;1]. Here, theta only contains the
        % parameters in free_ids (the ones with thmin < thmax).
        % With lattice expressions, output k in the leaf i-numel(hp_list) is instead given by l = leaves(i-numel(hp_list),k),
        % as the largest value over the terms of min(l.terms{t}*[theta;1]) (or smallest of max(...) if l.is_minmax is true).
        % worst_case_rows is the largest number of halfplanes and control laws that are evaluated for any parameter
        data;
    end
    properties (Access = protected)
        tree; solution;
    end

    methods
        function obj = pdaqp_tree(ptr,solution)
            obj.tree = pdaqp_handle(ptr,'free_tree'); obj.solution = solution;
            obj.data = pdaqpmex('tree',ptr);
        end

        function z = evaluate(obj,theta)
        % The solution for the parameters in each column of theta
            z = pdaqpmex('evaluate',obj.tree.ptr,theta);
        end

        function lambda = evaluate_dual(obj,theta)
        % The dual variables (requires that the tree was built with the option dual)
            lambda = pdaqpmex('evaluate_dual',obj.tree.ptr,theta);
        end

        function c = certify(obj,tol,eps,num_threads)
        % The largest difference between the tree and the explicit solution. c.certified is true if this is below tol. Sets
        % that do not contain a ball with radius eps (for parameters that are scaled to [-1,1]) are ignored.
        % If the tree uses clipping, the explicit solution is also clipped to the limits
            if(nargin < 2), tol = 1e-6; end
            if(nargin < 3), eps = 1e-8; end
            if(nargin < 4), num_threads = 0; end
            c = pdaqpmex('certify',obj.tree.ptr,obj.solution.ptr,eps,tol,num_threads);
        end

        function codegen(obj,varargin)
        % Generate the C function {fname}_evaluate(parameter,solution). Options (struct, or names and values):
        %    dir: directory for the code (default: 'codegen')
        %    fname: name of the .c and .h files, and prefix in the code (default: 'pdaqp')
        %    float_type: type of the real numbers (default: 'float')
        %    c_float_store: type of the stored real numbers (default: float_type)
        %    int_type: type of the integers (default: the smallest type that fits)
        %    compress: use a compressed representation (default: if it reduces the memory)
        %    store_transpose: also store the transposed feedbacks
        %    store_offset: store the position of the feedback that was used last
        %    reduce_parameters: first compute a few linear combinations of the parameters, if the tree only depends on these
        %                       (default: if it reduces the memory and the worst-case time)
        % store_transpose and store_offset cannot be used for trees with lattice expressions
            o = pdaqp_options(pdaqp_tree.codegen_options(),varargin{:});
            if(isempty(o.dir)), o.dir = 'codegen'; end
            if(isempty(o.fname)), o.fname = 'pdaqp'; end
            pdaqpmex('codegen',obj.tree.ptr,o);
        end
    end

    methods (Static)
        function names = codegen_options()
            names = {'dir','fname','float_type','c_float_store','int_type','compress','store_transpose','store_offset', ...
                'reduce_parameters'};
        end
    end
end
