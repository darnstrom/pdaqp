function options = pdaqp_options(names,varargin)
% Struct with all names as fields, from a struct or names and values. (Empty for options that are not given)
if(numel(varargin) == 1 && isstruct(varargin{1}))
    given = varargin{1};
else
    if(mod(numel(varargin),2) ~= 0), error('pdaqp:input','A value is missing for an option'); end
    given = struct();
    for i = 1:2:numel(varargin), given.(varargin{i}) = varargin{i+1}; end
end
options = struct();
for i = 1:numel(names), options.(names{i}) = []; end
given_names = fieldnames(given);
for i = 1:numel(given_names)
    if(~any(strcmp(given_names{i},names)))
        error('pdaqp:input','%s is not a valid option. The options are: %s',given_names{i},strjoin(names,', '));
    end
    options.(given_names{i}) = given.(given_names{i});
end
end
