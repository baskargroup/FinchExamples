% Time-step study on the periodic square pulse (CD_CASE=pulse ./run_all.sh first).
% Figure 1: u(x) at t = 1 (one period), one panel per time step, with the exact solution.
% Figure 2: overshoot max(u) - 1, undershoot -min(u) and L2 error at t = 1 against the time step.
% Okabe-Ito colours.
here = fileparts(mfilename('fullpath'));
% CD_NU and CD_ROOT (environment) as for run_all.sh: another diffusivity and output folder
root = getenv('CD_ROOT'); if isempty(root), root = fullfile('output', 'pulse'); end
out  = fullfile(here, '..', root);
nu = str2double(getenv('CD_NU')); if isnan(nu), nu = 5e-4; end
dts  = [0.05 0.01 0.001 0.0001];
tags = {'DT0P05', 'DT0P01', 'DT0P001', 'DT0P0001'};
meth = {'galerkin', 'qs', 'oss', 'dss', 'dss_gauss'};
lab  = {'Galerkin', 'quasi-static', 'orthogonal', 'dynamic, nodal', 'dynamic, Gauss points'};
col  = {[0.6 0.6 0.6], [213 94 0]/255, [0 158 115]/255, [0 114 178]/255, [0 0 0]};
mrk  = {'s', 'o', '^', 'd', 'none'};
lst  = {'-', '-', '-', '-', '--'};
T = 1; nel = 100;
s = sqrt(4*nu*T);
exact = @(x) sum(cell2mat(arrayfun(@(k) 0.5*(erf((x - T + k - 0.2)/s) - erf((x - T + k - 0.4)/s)), ...
                                   (-2:2)', 'UniformOutput', false)), 1);
xe = linspace(0, 1, 4000);

f1 = figure('Position', [100 100 1200 800], 'Color', 'w');
tl = tiledlayout(2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
over = nan(numel(meth), numel(dts)); under = over; err = over;
for k = 1:numel(dts)
    nexttile; hold on; box on; grid on
    hl = plot(xe, exact(xe), 'k-', 'LineWidth', 0.8);
    h = gobjects(1, numel(meth));
    for m = 1:numel(meth)
        A = readmatrix(fullfile(out, meth{m}, tags{k}, 'solution.csv'));
        x = A(:, 1); u = A(:, 2);
        over(m, k) = max(u) - 1; under(m, k) = -min(u);
        err(m, k) = sqrt(sum((u - exact(x')').^2) / nel);   % nodal L2 error
        h(m) = plot([x; 1], [u; u(1)], 'Color', col{m}, 'LineStyle', lst{m}, ...
                    'Marker', mrk{m}, 'MarkerSize', 4, 'LineWidth', 1.3);
    end
    xlim([0.05 0.6]); ylim([-0.35 1.35]);
    title(sprintf('\\Deltat = %g  (Courant %g)', dts(k), dts(k)*nel), 'FontWeight', 'normal')
    xlabel('x'); ylabel('u')
    set(gca, 'FontSize', 13)
    if k == 1, legend([h hl], [lab {'exact'}], 'Location', 'northeast', 'FontSize', 10); end
end
title(tl, sprintf('u_t + u_x = %g u_{xx}, periodic, 100 elements (cell Péclet %g), t = 1', nu, 1/nel/(2*nu)), 'FontSize', 15)
exportgraphics(f1, fullfile(out, 'CD1D_Pulse_Solution.png'), 'Resolution', 200)

f2 = figure('Position', [100 100 1500 450], 'Color', 'w');
tl2 = tiledlayout(1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
data = {over, under, err}; yl = {'max(u) - 1', '-min(u)', 'L2 error at the nodes'};
for p = 1:3
    nexttile; hold on; box on; grid on
    for m = 1:numel(meth)
        plot(dts, data{p}(m, :), 'Color', col{m}, 'LineStyle', lst{m}, 'Marker', 'o', ...
             'MarkerFaceColor', col{m}, 'LineWidth', 1.6);
    end
    set(gca, 'XScale', 'log', 'XDir', 'reverse', 'FontSize', 13)
    xlabel('\Deltat'); ylabel(yl{p})
    if p == 1, legend(lab, 'Location', 'northwest', 'FontSize', 10); end
end
exportgraphics(f2, fullfile(out, 'CD1D_Pulse_Errors.png'), 'Resolution', 200)

names = {'max(u)-1', '-min(u)', 'L2 error'};
for p = 1:3
    fprintf('\n%s\n%-24s', names{p}, 'dt'); fprintf('%12g', dts); fprintf('\n');
    for m = 1:numel(meth), fprintf('%-24s', lab{m}); fprintf('%12.4g', data{p}(m, :)); fprintf('\n'); end
end
