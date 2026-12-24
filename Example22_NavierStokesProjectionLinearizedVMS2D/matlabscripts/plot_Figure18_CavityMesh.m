% Figure 18: the graded cavity mesh of the runs in output/nova/Main/LDC, alone, for the
% problem setup slide (tanh grading toward the walls, x = (1 + tanh(beta (2 xi - 1))/tanh(beta))/2).
% NS_NEL (default 128) and NS_GRADE (default 1.5) pick the mesh; every NS_SKIP-th line is
% drawn (default 1: the full mesh).
% Writes output/nova/Main/LDC/LDC_Mesh_N<n>_Graded.png.
clc; close all; clear;
S = plot_style();
here = fileparts(mfilename('fullpath'));
n = str2double(getenv('NS_NEL')); if isnan(n), n = 128; end
beta = str2double(getenv('NS_GRADE')); if isnan(beta), beta = 1.5; end
skip = str2double(getenv('NS_SKIP')); if isnan(skip), skip = 1; end
lw = 0.45 + 0.75*(skip > 1);
xa = 0.5*(1 + tanh(beta*(2*linspace(0, 1, n + 1) - 1))/tanh(beta));
x = xa(1:skip:end); m = numel(x);
fig = S.figure(1200, 1200);
ax = axes(fig, 'Position', [0.01 0.01 0.98 0.98]); hold(ax, 'on');
plot(ax, [x; x], repmat([0; 1], 1, m), 'k-', 'LineWidth', lw);
plot(ax, repmat([0; 1], 1, m), [x; x], 'k-', 'LineWidth', lw);
axis(ax, 'equal'); xlim(ax, [0 1]); ylim(ax, [0 1]); axis(ax, 'off');
fprintf('n = %d, beta = %.1f: smallest element %.5f, largest %.5f\n', n, beta, min(diff(xa)), max(diff(xa)));
out = fullfile(here, '..', 'output', 'nova', 'Main', 'LDC', sprintf('LDC_Mesh_N%d_Graded.png', n));
exportgraphics(fig, out, 'Resolution', 300, 'BackgroundColor', 'w');
fprintf('written: %s\n', out);
