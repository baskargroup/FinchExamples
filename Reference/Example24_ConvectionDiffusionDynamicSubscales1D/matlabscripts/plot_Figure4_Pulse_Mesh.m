% Periodic square pulse, nu = 1e-5, dt = 1e-4: mesh refinement (100 and 200 elements) for the
% quasi-static, orthogonal and dynamic (Gauss points) fine scales, with the exact solution.
% Runs: output/pulse_nu1e-5/<method>/DT0P0001 (100 elements) and
% output/pulse_nu1e-5_mesh/N<nel>/<method>/DT0P0001 (see the commands in that folder's README.txt).
here = fileparts(mfilename('fullpath'));
out  = fullfile(here, '..', 'output', 'pulse_nu1e-5_mesh');
nels = [100 200];
dirs = {fullfile(here, '..', 'output', 'pulse_nu1e-5'), fullfile(out, 'N200')};
meth = {'qs', 'oss', 'dss_gauss'};
lab  = {'quasi-static', 'orthogonal', 'dynamic, Gauss points'};
col  = {[213 94 0]/255, [0 158 115]/255, [0 114 178]/255};
mrk  = {'s', '^', 'o'};
nu = 1e-5; T = 1; dt = 1e-4; s = sqrt(4*nu*T);
exact = @(x) sum(cell2mat(arrayfun(@(k) 0.5*(erf((x - T + k - 0.2)/s) - erf((x - T + k - 0.4)/s)), ...
                                   (-2:2)', 'UniformOutput', false)), 1);
xe = linspace(0, 1, 8000);
f = figure('Position', [100 100 1300 560], 'Color', 'w');
tl = tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
fprintf('%-24s%10s%10s%12s\n', 'method, elements', 'max-1', '-min', 'L2 error');
for k = 1:numel(nels)
    nexttile; hold on; box on; grid on
    hl = plot(xe, exact(xe), 'k-', 'LineWidth', 1.2);
    h = gobjects(1, numel(meth));
    for m = 1:numel(meth)
        A = readmatrix(fullfile(dirs{k}, meth{m}, 'DT0P0001', 'solution.csv'));
        x = A(:, 1); u = A(:, 2);
        h(m) = plot([x; 1], [u; u(1)], 'Color', col{m}, 'Marker', mrk{m}, ...
                    'MarkerSize', 3, 'LineWidth', 1.3);
        fprintf('%-24s%10.4f%10.4f%12.4g\n', sprintf('%s, %d', lab{m}, nels(k)), max(u) - 1, -min(u), ...
                sqrt(sum((u - exact(x')').^2) / nels(k)));
    end
    xlim([0.1 0.5]); ylim([-0.25 1.25]);
    title(sprintf('%d elements (cell Péclet %g, Courant %g)', nels(k), 1/nels(k)/(2*nu), dt*nels(k)), 'FontWeight', 'normal')
    xlabel('x'); ylabel('u'); set(gca, 'FontSize', 13)
    if k == 1, legend([hl h], [{'exact'} lab], 'Location', 'south', 'FontSize', 11); end
end
title(tl, 'u_t + u_x = 10^{-5} u_{xx}, periodic, \Deltat = 10^{-4}, t = 1', 'FontSize', 15)
exportgraphics(f, fullfile(out, 'CD1D_Pulse_Mesh.png'), 'Resolution', 200)
