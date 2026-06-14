classdef OrtEnhancer < handle
%ORTENHANCER  Run the self-contained Q-WiSE ORT flatbuffer from MATLAB via Python.
%
%   The model is the whole pipeline:  mic[M, L] (raw 16 kHz waveform)
%   -> clean[L].  Inference runs through onnxruntime, called via MATLAB's
%   Python bridge and the qwise_ort_helper.py module (which keeps all the
%   numpy/dtype handling on the Python side).
%
%   Setup is handled by lab/run_qwise.sh: it creates a venv at lab/.pyenv
%   with onnxruntime + numpy, and run_simulation.m points MATLAB's pyenv
%   at that interpreter.
%
%   Usage:
%       enh   = OrtEnhancer('qwise.with_runtime_opt.ort', cfg.lab_root);
%       clean = enh.enhance(mic);     % mic = [L x N], clean = [L x 1]

    properties
        model_path
        helper_dir        % folder containing qwise_ort_helper.py (lab root)
    end

    properties (Access = private)
        helper_ = []      % cached py module handle
    end

    methods
        function obj = OrtEnhancer(model_path, helper_dir)
            if nargin < 1 || isempty(model_path)
                error('OrtEnhancer:NoPath', 'Provide a path to the ORT file.');
            end
            if ~isfile(model_path)
                error('OrtEnhancer:NotFound', 'ORT model not found:\n  %s', ...
                      model_path);
            end
            obj.model_path = model_path;
            if nargin < 2 || isempty(helper_dir)
                helper_dir = fileparts(fileparts(mfilename('fullpath'))); % lab/
            end
            obj.helper_dir = helper_dir;
        end

        function ready = is_ready(obj)
            [ready, ~] = obj.check();
        end

        function [ready, msg] = check(obj)
        %CHECK  Try to import the helper + load the model; return readiness
        %   and a diagnostic message (empty when ready).
            ready = false;  msg = '';
            try
                obj.ensure_helper_();
                ready = ~isempty(obj.helper_);
            catch ME
                msg = ME.message;
            end
        end

        function clean = enhance(obj, mic)
        %ENHANCE  Denoise an N-mic noisy array.
        %   mic   : [L x N] (samples x microphones)
        %   clean : [L x 1] enhanced mono speech
            if isempty(mic)
                clean = zeros(0, 1);
                return;
            end
            obj.ensure_helper_();
            [L, N] = size(mic);
            fprintf('[Q-WiSE] ORT enhance: sending %d mic channel(s) x %d samples\n', ...
                    N, L);

            % Column-major flatten (MATLAB mic(:)); the helper reshapes it
            % back with order='F' and transposes to [M, L].
            pa  = py.array.array('d', mic(:));
            res = obj.helper_.enhance(obj.model_path, pa, int64(L), int64(N));

            clean = double(res);
            clean = clean(:);
            if numel(clean) >= L
                clean = clean(1:L);
            end
        end

        function [clean, info] = enhance_metered(obj, mic, board_w, threshold_mw)
        %ENHANCE_METERED  Like enhance(), but also returns a power estimate
        %   (run_demo.py energy-meter algorithm) in `info`:
        %     info.power_mw, .threshold_mw, .rtf, .latency_ms, .audio_s,
        %     .src, .os
            if nargin < 3 || isempty(board_w),      board_w = 7.0;  end
            if nargin < 4 || isempty(threshold_mw), threshold_mw = 50.0; end
            info = struct();
            if isempty(mic)
                clean = zeros(0, 1);
                return;
            end
            obj.ensure_helper_();
            [L, N] = size(mic);
            fprintf(['[Q-WiSE] ORT enhance (metered): %d mic channel(s) ' ...
                     'x %d samples\n'], N, L);

            pa  = py.array.array('d', mic(:));
            res = obj.helper_.enhance_metered(obj.model_path, pa, ...
                      int64(L), int64(N), board_w, threshold_mw);

            clean = double(res.get('clean'));
            clean = clean(:);
            if numel(clean) >= L
                clean = clean(1:L);
            end
            info.power_mw     = double(res.get('power_mw'));
            info.threshold_mw = double(res.get('threshold_mw'));
            info.rtf          = double(res.get('rtf'));
            info.latency_ms   = double(res.get('latency_ms'));
            info.audio_s      = double(res.get('audio_s'));
            info.src          = char(res.get('src'));
            info.os           = char(res.get('os'));
        end
    end

    methods (Access = private)
        function ensure_helper_(obj)
        %ENSURE_HELPER_  Make sure MATLAB has a usable Python, import the
        %   qwise_ort_helper module, and pre-load the ORT session.
            if ~isempty(obj.helper_), return; end

            % --- verify a Python is configured -------------------------
            try
                pe = pyenv;
            catch
                pe = struct('Version', '', 'Executable', '');
            end
            if strlength(string(pe.Version)) == 0
                error('OrtEnhancer:NoPython', ...
                    ['MATLAB has no Python configured. Run lab/run_qwise.sh ' ...
                     '(creates lab/.pyenv) or set:\n' ...
                     '  pyenv(''Version'', ''%s/.pyenv/bin/python3'')'], ...
                    obj.helper_dir);
            end

            % --- make the helper importable ----------------------------
            P = py.sys.path;
            found = false;
            Pc = cell(P);
            for i = 1:numel(Pc)
                if strcmp(char(Pc{i}), obj.helper_dir), found = true; break; end
            end
            if ~found
                insert(P, int32(0), obj.helper_dir);
            end

            % --- import + load the session -----------------------------
            try
                obj.helper_ = py.importlib.import_module('qwise_ort_helper');
            catch ME
                error('OrtEnhancer:HelperImport', ...
                    ['Could not import qwise_ort_helper from\n  %s\n' ...
                     'using Python: %s\n' ...
                     'Make sure onnxruntime + numpy are installed for that ' ...
                     'interpreter (run lab/run_qwise.sh).\nUnderlying error: %s'], ...
                    obj.helper_dir, char(pe.Executable), ME.message);
            end
            obj.helper_.load(obj.model_path);
        end
    end
end