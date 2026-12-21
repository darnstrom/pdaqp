function install_pdaqp(archive)
% Download and install the MATLAB interface in the folder pdaqp-matlab (in the current folder). To install, run
%
%    websave('install_pdaqp.m','https://raw.githubusercontent.com/darnstrom/pdaqp/main/interfaces/matlab/install_pdaqp.m');
%    install_pdaqp
%
% install_pdaqp(archive) instead installs from an archive that has been created with make_pdaqp('package')

target = fullfile(pwd,'pdaqp-matlab');
clear pdaqpmex
if(mislocked('pdaqpmex'))
    error('pdaqp:install','pdaqp is in use. Clear all pdaqp problems and trees (or restart MATLAB), and try again');
end

if(nargin < 1)
    if(exist('OCTAVE_VERSION','builtin'))
        error('pdaqp:install','There are no binaries for Octave. Use make_pdaqp to build the interface');
    end
    name = sprintf('pdaqp-matlab-%s.tar.gz',computer('arch'));
    fprintf('Downloading %s...\n',name);
    archive = [tempname() '.tar.gz'];
    websave(archive,['https://github.com/darnstrom/pdaqp/releases/latest/download/' name]);
    remove_archive = onCleanup(@() delete(archive));
end

fprintf('Unpacking to %s...\n',target);
untar(archive,target);
addpath(target);
if(savepath() ~= 0)
    warning('pdaqp:install','The path could not be saved. Run addpath(''%s'') when MATLAB has been restarted',target);
end
fprintf('pdaqp has been installed. Use runtest_pdaqp to test the installation\n');
end
