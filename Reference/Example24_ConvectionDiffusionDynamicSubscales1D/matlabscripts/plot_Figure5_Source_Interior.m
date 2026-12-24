% Layer with a source (u_t + u_x = 1e-3 u_xx + 1, u(0) = u(1) = 0, t = 2) and interior layer
% (a = -2 (x - 0.5), nu = 1e-4, u(0) = 1, u(1) = -1, t = 5): quasi-static, orthogonal and dynamic
% (Gauss points) fine scales with the exact steady solution, dt = 0.01 and 0.0001.
% Runs: CD_CASE=source|interior julia reference_gauss.jl <method> <dt> output/<case>/<method>/DT<dt>
here = fileparts(mfilename('fullpath'));
out  = fullfile(here, '..', 'output');
cases = {'source', 'interior'};
dts  = [0.01 0.0001]; tags = {'DT0P01', 'DT0P0001'};
meth = {'qs', 'oss', 'dss_gauss'};
lab  = {'quasi-static', 'orthogonal', 'dynamic, Gauss points'};
col  = {[213 94 0]/255, [0 158 115]/255, [0 114 178]/255};
mrk  = {'s', '^', 'o'};
ex = {@(x) x - (exp((x - 1)/1e-3) - exp(-1/1e-3)) / (1 - exp(-1/1e-3)), ...
      @(x) -erf((x - 0.5)/sqrt(1e-4)) / erf(0.5/sqrt(1e-4))};
xl = {[0.7 1], [0.3 0.7]}; yl = {[-0.05 1.65], [-1.35 1.35]};
ttl = {'u_t + u_x = 10^{-3} u_{xx} + 1, 50 elements, t = 2', ...
       'u_t - 2(x - 0.5) u_x = 10^{-4} u_{xx}, 50 elements, t = 5'};
f = figure('Position', [100 100 1200 850], 'Color', 'w');
tl = tiledlayout(2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
for c = 1:2
    for k = 1:2
        nexttile; hold on; box on; grid on
        xe = linspace(xl{c}(1), xl{c}(2), 4000);
        hl = plot(xe, ex{c}(xe), 'k-', 'LineWidth', 1.2);
        h = gobjects(1, numel(meth));
        for m = 1:numel(meth)
            A = readmatrix(fullfile(out, cases{c}, meth{m}, tags{k}, 'solution.csv'));
            h(m) = plot(A(:, 1), A(:, 2), 'Color', col{m}, 'Marker', mrk{m}, 'MarkerSize', 5, 'LineWidth', 1.4);
        end
        xlim(xl{c}); ylim(yl{c});
        title(sprintf('%s,  \\Deltat = %g', ttl{c}, dts(k)), 'FontWeight', 'normal', 'FontSize', 12)
        xlabel('x'); ylabel('u'); set(gca, 'FontSize', 13)
        if c == 1 && k == 1, legend([hl h], [{'exact (steady)'} lab], 'Location', 'northwest', 'FontSize', 11); end
    end
end
exportgraphics(f, fullfile(out, 'CD1D_Source_Interior.png'), 'Resolution', 200)
