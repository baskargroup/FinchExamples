% Figure 14: Taylor-Green vortex, Re = 100, relative velocity error (L2) at
% t = 1: against the mesh size (dt = 0.5 h, 16^2 to 256^2) and against the time
% step on 128^2 (BDF2, second-order extrapolation). error.csv: NEL, dt, eu, ep.
clc; close all; clear;
setenv('CDI_FS', '22');
S = plot_style();
here = fileparts(mfilename('fullpath'));
N = @(run) readmatrix(fullfile(here, '..', 'output', 'nova', run, 'error.csv'));
F = exp(-8*pi^2/100); rel = @(e) e(3) / (F/sqrt(2));
blue = [0 114 178]/255;
n = [16 32 64 128 256]; runs = {'TGV2D_Re100_Convergence/TGV2D_Re100_CPU_S0P5_N16', 'TGV2D_Re100_Convergence/TGV2D_Re100_CPU_S0P5_N32', 'TGV2D_Re100_Convergence/TGV2D_Re100_CPU_S0P5_N64', 'TGV2D_Re100_Convergence/TGV2D_Re100_CPU_S0P5_N128', 'TGV2D_Re100_Convergence/TGV2D_Re100_GPU_S0P5_N256'};
eh = cellfun(@(r) rel(N(r)), runs); h = 1./n;
et = arrayfun(@(k) N(sprintf('TGV2D_Re100_Convergence/TGV2D_Re100_CPU_S0P5_N128_DT1by%d', k)), [16 32 64 128], 'UniformOutput', false);
dt = cellfun(@(e) e(2), et); edt = cellfun(rel, et);

fig = S.figure(1500, 600);
tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
ax1 = nexttile(tl); hold(ax1, 'on');
loglog(ax1, h, eh, 's-', 'Color', blue, 'LineWidth', 2.5, 'MarkerSize', 11, 'MarkerFaceColor', blue, 'DisplayName', 'computed');
loglog(ax1, h, 0.5*eh(1)*(h/h(1)).^2, 'k--', 'LineWidth', 1.5, 'DisplayName', 'slope 2');
set(ax1, 'XScale', 'log', 'YScale', 'log'); S.axes(ax1);
xlim(ax1, [1/360 1/11]); xticks(ax1, fliplr(h)); xticklabels(ax1, {'1/256', '1/128', '1/64', '1/32', '1/16'});
xlabel(ax1, 'Mesh size $h$'); ylabel(ax1, 'Relative velocity error ($L^2$)'); title(ax1, 'Convergence in space');
legend(ax1, 'Location', 'southeast', 'Box', 'off', 'TextColor', S.ink);
ax2 = nexttile(tl); hold(ax2, 'on');
loglog(ax2, dt, edt, 's-', 'Color', blue, 'LineWidth', 2.5, 'MarkerSize', 11, 'MarkerFaceColor', blue, 'DisplayName', 'computed');
loglog(ax2, dt, 0.5*edt(1)*(dt/dt(1)).^2, 'k--', 'LineWidth', 1.5, 'DisplayName', 'slope 2');
set(ax2, 'XScale', 'log', 'YScale', 'log'); S.axes(ax2);
xlim(ax2, [1/180 1/11]); xticks(ax2, fliplr(dt)); xticklabels(ax2, {'1/128', '1/64', '1/32', '1/16'});
xlabel(ax2, 'Time step $\Delta t$'); ylabel(ax2, 'Relative velocity error ($L^2$)'); title(ax2, 'Convergence in time, $128^2$');
legend(ax2, 'Location', 'southeast', 'Box', 'off', 'TextColor', S.ink);
for a = [ax1 ax2]
    set(a, 'TickLabelInterpreter', 'latex', 'FontSize', 22);
    set([a.XLabel a.YLabel a.Title], 'Interpreter', 'latex', 'FontSize', 24);
    a.Title.String = {a.Title.String, ''}; a.Title.FontWeight = 'normal';
end
set(findall(fig, 'Type', 'legend'), 'Interpreter', 'latex', 'FontSize', 20);
fprintf('space: %s rates %s\ntime: dt %s err %s rates %s\n', mat2str(eh, 3), mat2str(log2(eh(1:end-1)./eh(2:end)), 3), mat2str(dt, 3), mat2str(edt, 3), mat2str(log2(edt(1:end-1)./edt(2:end)), 3));
exportgraphics(fig, fullfile(here, '..', 'output', 'nova', 'Figure14_TaylorGreenConvergence.png'), 'Resolution', 200, 'BackgroundColor', 'w');
