function make_pdaqp(varargin)
% Build the MATLAB/Octave interface. Requires CMake and a C++17 compiler (see "mex -setup C++").
%
%    make_pdaqp
%    make_pdaqp('-DDAQP_SOURCE_DIR=path/to/daqp'), if DAQP should not be downloaded. (All other arguments are given to CMake)
%    make_pdaqp('package'): also create an archive that can be installed with install_pdaqp

is_octave = exist('OCTAVE_VERSION','builtin') ~= 0;
matlab_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(fileparts(matlab_dir));
build_dir = fullfile(root_dir,'build-matlab');

package = strcmp(varargin,'package');
varargin = varargin(~package);

% The library is linked statically
configure = sprintf('cmake -S "%s" -B "%s" -DBUILD_SHARED_LIBS=OFF -DCMAKE_BUILD_TYPE=Release',root_dir,build_dir);
for i = 1:numel(varargin), configure = sprintf('%s "%s"',configure,varargin{i}); end
run_command(configure);
run_command(sprintf('cmake --build "%s" --config Release --parallel 4 --target pdaqp',build_dir));

libs = {};
for name = {'pdaqp','pdaqp_daqp'}
    candidates = {fullfile(build_dir,['lib' name{1} '.a']),fullfile(build_dir,'Release',[name{1} '.lib'])};
    found = cellfun(@(f) exist(f,'file') == 2,candidates);
    if(any(found)), libs{end+1} = candidates{find(found,1)}; end %#ok<AGROW>
end

args = [{['-I' fullfile(root_dir,'include')],fullfile(matlab_dir,'pdaqpmex.cpp')},libs];
start_dir = cd(matlab_dir);
restore = onCleanup(@() cd(start_dir));
if(is_octave)
    mex(args{:});
elseif(ispc)
    mex('-O','-R2017b',args{:});
elseif(ismac)
    mex('-O','-R2017b',args{:});
else % MATLAB has its own version of libstdc++, which can be too old => link it statically
     % (LINKLIBS is replaced since it by default contains -lstdc++, which overrides -static-libstdc++)
     % (LINKLIBS also contains the libraries that are given as arguments, so these are included here instead)
    mex('-O','-R2017b','LDFLAGS=$LDFLAGS -static-libstdc++ -static-libgcc -pthread',...
        ['LINKLIBS=' sprintf('"%s" ',libs{:}) '-L"' fullfile(matlabroot,'bin','glnxa64') '" -lmx -lmex -lmat -lm'],...
        args{1:2});
end
addpath(matlab_dir);
fprintf('The interface has been built. The folder %s has been added to the path (use savepath to keep it there)\n',matlab_dir);
if(any(package)), create_package(matlab_dir,root_dir); end
end

function create_package(matlab_dir,root_dir)
folder = tempname();
mkdir(folder);
remove_folder = onCleanup(@() rmdir(folder,'s'));
files = {'pdaqp.m','pdaqp_tree.m','pdaqp_handle.m','pdaqp_options.m','runtest_pdaqp.m',['pdaqpmex.' mexext()]};
for i = 1:numel(files), copyfile(fullfile(matlab_dir,files{i}),folder); end
copyfile(fullfile(matlab_dir,'examples','basic.m'),fullfile(folder,'example_pdaqp.m'));
copyfile(fullfile(root_dir,'LICENSE'),folder);
archive = fullfile(matlab_dir,sprintf('pdaqp-matlab-%s.tar.gz',computer('arch')));
contents = dir(folder);
tar(archive,{contents(~[contents.isdir]).name},folder);
fprintf('Created %s\n',archive);
end

function run_command(command)
[status,output] = system(command);
if(status ~= 0), error('pdaqp:build','%s failed:\n%s',command,output); end
end
