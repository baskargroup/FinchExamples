% Figure 3: Taylor-Green on 128^2, velocity error at t = 1 against the time
% step, BDF2 with second-order extrapolation and BDF1 with first-order.
clc; close all; clear;
setenv('CDI_FS', '20');
S = plot_style();
here = fileparts(mfilename('fullpath'));
N = @(run) readmatrix(fullfile(here, '..', 'output', 'nova', run, 'error.csv'));
F = exp(-8*pi^2/100); rel = @(e) e(3) / (F/sqrt(2));
f = [16 8 4 2];
e2 = arrayfun(@(k) N(sprintf('TGV2D_Re100_Convergence/TGV2D_Re100_CPU_S0P5_N128_DT1by%d', 256/k)), f, 'UniformOutput', false);
e1 = arrayfun(@(k) N(sprintf('tgv_128_bdf1_dt%d', k)), f, 'UniformOutput', false);
dt = cellfun(@(e) e(2), e2); r2 = cellfun(rel, e2); r1 = cellfun(rel, e1);
fig = S.figure(760, 560); ax = axes(fig); hold(ax, 'on');
loglog(ax, dt, r1, 'o--', 'Color', S.orange, 'LineWidth', 2.5, 'MarkerSize', 10, 'MarkerFaceColor', S.orange, 'DisplayName', 'BDF1, first-order a');
loglog(ax, dt, r2, 's-', 'Color', S.blue, 'LineWidth', 2.5, 'MarkerSize', 10, 'MarkerFaceColor', S.blue, 'DisplayName', 'BDF2, second-order a');
loglog(ax, dt, 0.6*r1(1)*(dt/dt(1)).^1, 'k:', 'LineWidth', 1.5, 'DisplayName', 'slope 1');
loglog(ax, dt, 0.6*r2(1)*(dt/dt(1)).^2, 'k-', 'LineWidth', 1.0, 'DisplayName', 'slope 2');
set(ax, 'XScale', 'log', 'YScale', 'log'); S.axes(ax);
xlabel(ax, 'Time step (\Delta t)'); ylabel(ax, 'Relative velocity error (L^2)');
legend(ax, 'Location', 'southeast', 'Box', 'off', 'TextColor', S.ink);
title(ax, 'Taylor-Green 128^2: error at t = 1');
exportgraphics(fig, fullfile(here, '..', 'output', 'nova', 'Figure3_TemporalConvergence.png'), 'Resolution', 200, 'BackgroundColor', 'w');
fprintf('dt: %s\nBDF2: %s rates %s\nBDF1: %s rates %s\n', mat2str(dt, 3), mat2str(r2, 3), mat2str(log2(r2(1:end-1)./r2(2:end)), 3), mat2str(r1, 3), mat2str(log2(r1(1:end-1)./r1(2:end)), 3));
