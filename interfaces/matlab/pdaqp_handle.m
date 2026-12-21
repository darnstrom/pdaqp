classdef pdaqp_handle < handle
% Owns memory that is allocated by the library
    properties (SetAccess = protected)
        ptr; free_command;
    end
    methods
        function obj = pdaqp_handle(ptr,free_command)
            obj.ptr = ptr; obj.free_command = free_command;
        end
        function delete(obj)
            if(~isempty(obj.ptr)), pdaqpmex(obj.free_command,obj.ptr); end
        end
    end
end
