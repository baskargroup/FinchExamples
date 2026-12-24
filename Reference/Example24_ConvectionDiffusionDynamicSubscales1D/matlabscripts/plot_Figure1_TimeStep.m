% Time-step study of the fine-scale models (run_all.sh first).
% Figure 1: u(x) at t = 2 near the boundary layer, one panel per time step.
% Figure 2: overshoot max(u) - 1 at t = 2 against the time step.
% Okabe-Ito colours. orthogonal: projection without boundary values (main.jl CD_METHOD=oss).
here = fileparts(mfilename('fullpath'));
out  = fullfile(here, '..', 'output');
dts  = [0.1 0.01 0.001 0.0001];
tags = {'DT0P1', 'DT0P01', 'DT0P001', 'DT0P0001'};
meth = {'galerkin', 'qs', 'oss', 'dss', 'dss_gauss'};
lab  = {'Galerkin', 'quasi-static', 'orthogonal', 'dynamic, nodal', 'dynamic, Gauss points'};
col  = {[0.6 0.6 0.6], [213 94 0]/255, [0 158 115]/255, [0 114 178]/255, [0 0 0]};
mrk  = {'s', 'o', '^', 'd', 'none'};
lst  = {'-', '-', '-', '-', '--'};
nu = 1e-3;
xe = linspace(0.8, 1, 2000); ue = (1 - exp((xe - 1)/nu)) / (1 - exp(-1/nu));

f1 = figure('Position', [100 100 1200 800], 'Color', 'w');
tl = tiledlayout(2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
over = nan(numel(meth), numel(dts));
for k = 1:numel(dts)
    nexttile; hold on; box on; grid on
    hl = plot(xe, ue, 'k-', 'LineWidth', 0.8);
    h = gobjects(1, numel(meth));
    for m = 1:numel(meth)
        A = readmatrix(fullfile(out, meth{m}, tags{k}, 'solution.csv'));
        over(m, k) = max(A(:, 2)) - 1;
        h(m) = plot(A(:, 1), A(:, 2), 'Color', col{m}, 'LineStyle', lst{m}, ...
                    'Marker', mrk{m}, 'MarkerSize', 5, 'LineWidth', 1.4);
    end
    xlim([0.8 1]); ylim([-0.1 2]);
    title(sprintf('\\Deltat = %g  (Courant %g)', dts(k), dts(k)*50), 'FontWeight', 'normal')
    xlabel('x'); ylabel('u')
    set(gca, 'FontSize', 13)
    if k == 1, legend([h hl], [lab {'exact (steady)'}], 'Location', 'northwest', 'FontSize', 11); end
end
title(tl, 'u_t + u_x = 10^{-3} u_{xx}, 50 elements (cell Péclet 10), t = 2', 'FontSize', 15)
exportgraphics(f1, fullfile(out, 'CD1D_TimeStep_Solution.png'), 'Resolution', 200)

f2 = figure('Position', [100 100 700 500], 'Color', 'w'); hold on; box on; grid on
for m = 1:numel(meth)
    semilogx(dts, over(m, :), 'Color', col{m}, 'LineStyle', lst{m}, 'Marker', 'o', ...
             'MarkerFaceColor', col{m}, 'LineWidth', 1.6);
end
set(gca, 'XScale', 'log', 'XDir', 'reverse', 'FontSize', 13)
xlabel('\Deltat'); ylabel('max(u) - 1 at t = 2')
legend(lab, 'Location', 'northwest')
exportgraphics(f2, fullfile(out, 'CD1D_TimeStep_Overshoot.png'), 'Resolution', 200)

fprintf('%-24s', 'dt'); fprintf('%12g', dts); fprintf('\n');
for m = 1:numel(meth), fprintf('%-24s', lab{m}); fprintf('%12.4g', over(m, :)); fprintf('\n'); end
