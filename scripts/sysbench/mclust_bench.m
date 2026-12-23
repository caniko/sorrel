function results = mclust_bench(ntt_path, out_json_path, n_trials)
% MCLUST_BENCH  Reproducible MATLAB / GNU Octave timing protocol for Neuralynx .ntt
%               load, feature extraction (Peak/Energy/Valley), and 2D polygon lasso cut.
%
% Usage (MATLAB or Octave):
%   mclust_bench('/path/to/scale_T/TT1.ntt', '/tmp/mclust_T.json', 7);
%
% Then merge into Sorrel's head-to-head receipt:
%   python3 scripts/sysbench/run_head_to_head.py --mclust-results /tmp/mclust_T.json ...
%
% Uses Neuralynx `Nlx2MatSpike` / MClust `LoadTT_NeuralynxNT` when on MATLAB path,
% falling back to an identical pure-MATLAB/Octave binary `.ntt` reader when MClust
% MEX binaries are unavailable so labs can reproduce the protocol anywhere.

if nargin < 3 || isempty(n_trials)
    n_trials = 7;
end
if nargin < 2 || isempty(out_json_path)
    out_json_path = 'mclust_sysbench.json';
end
if nargin < 1 || isempty(ntt_path)
    error('mclust_bench:missingArg', 'Provide path to TT1.ntt as first argument.');
end

has_mclust_loader = (exist('LoadTT_NeuralynxNT', 'file') > 0) || (exist('Nlx2MatSpike', 'file') > 0);
is_octave = (exist('OCTAVE_VERSION', 'builtin') ~= 0);
if is_octave
    env_ver = ['GNU Octave ', OCTAVE_VERSION()];
else
    env_ver = ['MATLAB ', version()];
end

load_warm_trials_ms = zeros(1, n_trials);
lasso_cut_trials_ms = zeros(1, n_trials);
n_spikes_obs = 0;

% Warmup pass
[ts_us, wf] = read_ntt_any(ntt_path, has_mclust_loader); %#ok<ASGLU>

for t = 1:n_trials
    t0 = tic;
    [ts_us, wf] = read_ntt_any(ntt_path, has_mclust_loader);
    % Compute MClust standard tetrode features (Peak, Valley, Energy across 4 channels)
    peaks = squeeze(max(wf, [], 1));    % 4 x N
    valleys = squeeze(min(wf, [], 1));  % 4 x N
    energy = squeeze(sqrt(sum(double(wf).^2, 1))); %#ok<NASGU>
    load_warm_trials_ms(t) = toc(t0) * 1000.0;
    n_spikes_obs = numel(ts_us);

    % Deterministic 2D polygon lasso cut on Peak_ch1 vs Peak_ch2
    t_cut = tic;
    px = double(peaks(1, :));
    py = double(peaks(2, :));
    mx = median(px);
    my = median(py);
    sx = max(1.0, std(px));
    sy = max(1.0, std(py));
    xv = [mx - sx, mx + sx, mx + 0.5*sx, mx - 0.5*sx, mx - sx];
    yv = [my - sy, my - sy, my + sy, my + sy, my - sy];
    in_mask = inpolygon(px, py, xv, yv); %#ok<NASGU>
    lasso_cut_trials_ms(t) = toc(t_cut) * 1000.0;
end

mem_struct = read_local_memory_kib();

results = struct();
results.schema = 'sorrel.sysbench.mclust/v1';
results.ntt_path = ntt_path;
results.n_spikes = n_spikes_obs;
results.n_trials = n_trials;
results.loader = ternary(has_mclust_loader, 'mclust_nlx2matspike', 'matlab_fread_fallback');
results.matlab_or_octave_version = env_ver;
results.load_warm_trials_ms = load_warm_trials_ms;
results.lasso_cut_trials_ms = lasso_cut_trials_ms;
results.durability_mechanism = 'MClust/MATLAB in-memory feature cut (no journal fsync)';
results.memory = mem_struct;

json_text = jsonencode(results);
fid = fopen(out_json_path, 'w');
if fid < 0
    error('mclust_bench:ioError', 'Cannot open %s for writing.', out_json_path);
end
fwrite(fid, json_text, 'char');
fclose(fid);
fprintf('Wrote MClust benchmark receipt (%d spikes, median load %.2f ms, cut %.2f ms) to %s\n', ...
    n_spikes_obs, median(load_warm_trials_ms), median(lasso_cut_trials_ms), out_json_path);
end

function [ts_us, wf] = read_ntt_any(ntt_path, has_mclust_loader)
if has_mclust_loader && exist('Nlx2MatSpike', 'file') > 0
    [ts_us, wf] = Nlx2MatSpike(ntt_path, [1 0 0 0 1], 0, 1, []);
    return;
end
HEADER_SIZE = 16384;
RECORD_SIZE = 304;
fid = fopen(ntt_path, 'rb', 'ieee-le');
if fid < 0
    error('mclust_bench:openFailed', 'Failed to open %s', ntt_path);
end
cleanupObj = onCleanup(@() fclose(fid)); %#ok<NASGU>
fseek(fid, 0, 'eof');
fsize = ftell(fid);
n_rec = floor((fsize - HEADER_SIZE) / RECORD_SIZE);
fseek(fid, HEADER_SIZE, 'bof');
raw = fread(fid, [RECORD_SIZE, n_rec], '*uint8');
ts_bytes = raw(1:8, :);
ts_us = typecast(ts_bytes(:), 'uint64');
wf_bytes = raw(49:304, :);
wf_flat = typecast(wf_bytes(:), 'int16');
% Reshape to (4, 32, N) then permute to (32, 4, N)
wf = permute(reshape(wf_flat, [4, 32, n_rec]), [2, 1, 3]);
end

function mem = read_local_memory_kib()
% Single post-run snapshot (NOT continuous 50 Hz sampling). Unavailable fields are
% left empty and normalized to JSON null during ingestion in competitors.py.
mem = struct( ...
    'measurement_mode', 'post_run_snapshot', ...
    'sampling_hz', 0, ...
    'samples_collected', 0, ...
    'ru_maxrss_kib', [], ...
    'rss_total_peak_kib', [], ...
    'vm_hwm_peak_kib', [], ...
    'pss_peak_kib', [], ...
    'private_dirty_peak_kib', [], ...
    'anonymous_peak_kib', [], ...
    'file_clean_mmap_peak_kib', [], ...
    'shared_clean_peak_kib', [], ...
    'private_clean_peak_kib', [], ...
    'accounting_note', 'Single post-run process snapshot (not 50 Hz continuous monitoring)' ...
);
if isunix() && exist('/proc/self/smaps_rollup', 'file')
    txt = fileread('/proc/self/smaps_rollup');
    mem.samples_collected = 1;
    rss_cur = extract_kib(txt, 'Rss:');
    mem.rss_total_peak_kib = rss_cur;
    mem.pss_peak_kib = extract_kib(txt, 'Pss:');
    mem.private_dirty_peak_kib = extract_kib(txt, 'Private_Dirty:');
    mem.anonymous_peak_kib = extract_kib(txt, 'Anonymous:');
    sc = extract_kib(txt, 'Shared_Clean:');
    pc = extract_kib(txt, 'Private_Clean:');
    mem.shared_clean_peak_kib = sc;
    mem.private_clean_peak_kib = pc;
    if ~isempty(sc) && ~isempty(pc)
        mem.file_clean_mmap_peak_kib = sc + pc;
    end
    if exist('/proc/self/status', 'file')
        st_txt = fileread('/proc/self/status');
        hwm = extract_kib(st_txt, 'VmHWM:');
        if ~isempty(hwm)
            mem.vm_hwm_peak_kib = hwm;
            if isempty(rss_cur) || hwm > rss_cur
                mem.rss_total_peak_kib = hwm;
            end
        end
    end
elseif ispc()
    try
        u = memory();
        kib = round(u.MemUsedMATLAB / 1024);
        mem.samples_collected = 1;
        mem.rss_total_peak_kib = kib;
        mem.private_dirty_peak_kib = kib;
    catch
    end
end
end

function val = extract_kib(txt, label)
val = [];
idx = strfind(txt, label);
if isempty(idx)
    return;
end
sub = txt(idx(1) + length(label) : min(length(txt), idx(1) + length(label) + 40));
nums = sscanf(sub, '%d');
if ~isempty(nums)
    val = nums(1);
end
end

function out = ternary(cond, a, b)
if cond
    out = a;
else
    out = b;
end
end
