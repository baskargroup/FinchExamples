% Figure 15: the cavity mesh of NS_GRADE (tanh grading toward the walls,
% x = (1 + tanh(beta (2 xi - 1))/tanh(beta))/2) next to the uniform mesh.
% NS_NEL (default 32) and NS_GRADE (default 1.5) pick the mesh drawn.
clc; close all; clear;
S = plot_style();
here = fileparts(mfilename('fullpath'));
n = str2double(getenv('NS_NEL')); if isnan(n), n = 32; end
beta = str2double(getenv('NS_GRADE')); if isnan(beta), beta = 1.5; end
xi = linspace(0, 1, n + 1);
xg = 0.5*(1 + tanh(beta*(2*xi - 1))/tanh(beta));
fig = S.figure(1500, 760);
tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
names = {sprintf('Uniform, $%d \\times %d$', n, n), sprintf('Graded, $%d \\times %d$, $\\beta = %.1f$', n, n, beta)};
X = {xi, xg};
for k = 1:2
    ax = nexttile(tl); hold(ax, 'on');
    x = X{k};
    plot(ax, [x; x], repmat([0; 1], 1, n + 1), 'k-', 'LineWidth', 0.6);
    plot(ax, repmat([0; 1], 1, n + 1), [x; x], 'k-', 'LineWidth', 0.6);
    axis(ax, 'equal'); xlim(ax, [0 1]); ylim(ax, [0 1]); box(ax, 'on');
    set(ax, 'TickLabelInterpreter', 'latex', 'FontSize', 20, 'XTick', 0:0.5:1, 'YTick', 0:0.5:1);
    xlabel(ax, '$x$', 'Interpreter', 'latex', 'FontSize', 24); ylabel(ax, '$y$', 'Interpreter', 'latex', 'FontSize', 24);
    title(ax, {names{k}, ''}, 'Interpreter', 'latex', 'FontSize', 24, 'FontWeight', 'normal');
    fprintf('%s: smallest element %.5f, largest %.5f\n', names{k}, min(diff(x)), max(diff(x)));
end
out = fullfile(here, '..', 'output', sprintf('mesh_graded_n%d_beta%.1f.png', n, beta));
exportgraphics(fig, out, 'Resolution', 200, 'BackgroundColor', 'w');
fprintf('written: %s\n', out);
