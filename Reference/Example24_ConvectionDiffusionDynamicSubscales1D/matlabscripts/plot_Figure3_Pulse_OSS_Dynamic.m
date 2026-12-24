% Periodic square pulse: quasi-static, orthogonal and dynamic (Gauss points) fine scales with the exact solution
% only (CD_CASE=pulse ./run_all.sh first). u(x) at t = 1, one panel per time step.
% CD_NU and CD_ROOT (environment) as for run_all.sh. Okabe-Ito colours.
here = fileparts(mfilename('fullpath'));
root = getenv('CD_ROOT'); if isempty(root), root = fullfile('output', 'pulse'); end
out  = fullfile(here, '..', root);
nu = str2double(getenv('CD_NU')); if isnan(nu), nu = 5e-4; end
dts  = [0.05 0.01 0.001 0.0001];
tags = {'DT0P05', 'DT0P01', 'DT0P001', 'DT0P0001'};
meth = {'qs', 'oss', 'dss_gauss'};
lab  = {'quasi-static', 'orthogonal', 'dynamic, Gauss points'};
col  = {[213 94 0]/255, [0 158 115]/255, [0 114 178]/255};
mrk  = {'s', '^', 'o'};
T = 1; nel = 100; s = sqrt(4*nu*T);
exact = @(x) sum(cell2mat(arrayfun(@(k) 0.5*(erf((x - T + k - 0.2)/s) - erf((x - T + k - 0.4)/s)), ...
                                   (-2:2)', 'UniformOutput', false)), 1);
xe = linspace(0, 1, 4000);
f = figure('Position', [100 100 1200 800], 'Color', 'w');
tl = tiledlayout(2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
for k = 1:numel(dts)
    nexttile; hold on; box on; grid on
    hl = plot(xe, exact(xe), 'k-', 'LineWidth', 1.2);
    h = gobjects(1, numel(meth));
    for m = 1:numel(meth)
        A = readmatrix(fullfile(out, meth{m}, tags{k}, 'solution.csv'));
        h(m) = plot([A(:, 1); 1], [A(:, 2); A(1, 2)], 'Color', col{m}, 'Marker', mrk{m}, ...
                    'MarkerSize', 4, 'LineWidth', 1.4);
    end
    xlim([0.05 0.6]); ylim([-0.35 1.35]);
    title(sprintf('\\Deltat = %g  (Courant %g)', dts(k), dts(k)*nel), 'FontWeight', 'normal')
    xlabel('x'); ylabel('u'); set(gca, 'FontSize', 13)
    if k == 1, legend([hl h], [{'exact'} lab], 'Location', 'northeast', 'FontSize', 11); end
end
title(tl, sprintf('u_t + u_x = %g u_{xx}, periodic, 100 elements (cell Péclet %g), t = 1', nu, 1/nel/(2*nu)), 'FontSize', 15)
exportgraphics(f, fullfile(out, 'CD1D_Pulse_OSS_Dynamic.png'), 'Resolution', 200)
