% Interior layer (a = -2 (x - 0.5), nu = 1e-4, t = 5, dt = 1e-4): uniform mesh (h = 0.02) and
% locally refined mesh (h = 0.005 on [0.4, 0.6]); quasi-static, orthogonal and dynamic (Gauss points)
% fine scales with the exact steady solution.
% Runs: CD_CASE=interior [CD_MESH=refined] julia reference_gauss.jl <method> 0.0001 output/interior[_refined]/<method>/DT0P0001
here = fileparts(mfilename('fullpath'));
out  = fullfile(here, '..', 'output');
dirs = {'interior', 'interior_refined'};
ttl  = {'uniform mesh, h = 0.02', 'refined mesh, h = 0.005 on [0.4, 0.6]'};
meth = {'qs', 'oss', 'dss_gauss'};
lab  = {'quasi-static', 'orthogonal', 'dynamic, Gauss points'};
col  = {[213 94 0]/255, [0 158 115]/255, [0 114 178]/255};
mrk  = {'s', '^', 'o'};
ex = @(x) -erf((x - 0.5)/sqrt(1e-4)) / erf(0.5/sqrt(1e-4));
xe = linspace(0.4, 0.6, 4000);
f = figure('Position', [100 100 1300 560], 'Color', 'w');
tl = tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
for k = 1:2
    nexttile; hold on; box on; grid on
    hl = plot(xe, ex(xe), 'k-', 'LineWidth', 1.2);
    h = gobjects(1, numel(meth));
    for m = 1:numel(meth)
        A = readmatrix(fullfile(out, dirs{k}, meth{m}, 'DT0P0001', 'solution.csv'));
        h(m) = plot(A(:, 1), A(:, 2), 'Color', col{m}, 'Marker', mrk{m}, 'MarkerSize', 5, 'LineWidth', 1.4);
    end
    xlim([0.4 0.6]); ylim([-1.3 1.3]);
    title(ttl{k}, 'FontWeight', 'normal'); xlabel('x'); ylabel('u'); set(gca, 'FontSize', 13)
    if k == 1, legend([hl h], [{'exact (steady)'} lab], 'Location', 'northeast', 'FontSize', 11); end
end
title(tl, 'u_t - 2(x - 0.5) u_x = 10^{-4} u_{xx}, \Deltat = 10^{-4}, t = 5', 'FontSize', 15)
exportgraphics(f, fullfile(out, 'CD1D_Interior_Refined.png'), 'Resolution', 200)
