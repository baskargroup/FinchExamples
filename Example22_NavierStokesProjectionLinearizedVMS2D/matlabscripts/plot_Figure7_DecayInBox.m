% Figure 7: no-slip decay in a box, Re = 1000, 32 x 32: kinetic energy in time.
% Left: the three convective forms at Courant number 5. Right: s = 1/2 at
% Courant number 1 with the wall term of the pressure Poisson equation as in
% the note (predicted normal velocity), with the prescribed one, and strong walls.
clc; close all; clear;
setenv('CDI_FS', '20');
S = plot_style();
here = fileparts(mfilename('fullpath'));
H = @(run) readmatrix(fullfile(here, '..', 'output', 'nova', run, 'history.csv'));
green = [0.04 0.42 0.18]; red = [0.69 0 0];
fig = S.figure(1500, 560);
tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

ax = nexttile(tl); hold(ax, 'on');
h = H('decay_s0_c5');  semilogy(ax, h(:,1), h(:,2), '-',  'Color', S.blue,   'LineWidth', 2.5, 'DisplayName', 's = 0 (advective)');
h = H('decay_s05_c5'); semilogy(ax, h(:,1), h(:,2), '--', 'Color', green,    'LineWidth', 2.5, 'DisplayName', 's = 1/2 (skew symmetric)');
h = H('decay_s1_c5');  semilogy(ax, h(:,1), h(:,2), '-',  'Color', red,      'LineWidth', 2.5, 'DisplayName', 's = 1 (conservative)');
P = readmatrix(fullfile(here, '..', 'output', 'nova', 'reference_linearized_paper', 're_1e+03_C_5.0.txt'));
semilogy(ax, P(:,1), P(:,3), 'k:', 'LineWidth', 2.0, 'DisplayName', 'monolithic, s = 1/2');
set(ax, 'YScale', 'log'); S.axes(ax); ylim(ax, [1e-2 1e3]); xlim(ax, [0 35]);
xlabel(ax, 'Time (t)'); ylabel(ax, 'Kinetic energy');
legend(ax, 'Location', 'northeast', 'Box', 'on', 'TextColor', S.ink, 'FontSize', 15);
title(ax, 'Convective form, Courant number 5');

ax = nexttile(tl); hold(ax, 'on');
h = H('decay_s05_c1');        semilogy(ax, h(:,1), h(:,2), '-',  'Color', red,   'LineWidth', 2.0, 'DisplayName', 'weak walls, predicted u.n in the Poisson term');
h = H('decay_s05_c1_uD');     semilogy(ax, h(:,1), h(:,2), '-',  'Color', green, 'LineWidth', 2.5, 'DisplayName', 'weak walls, prescribed u^D.n');
h = H('decay_c1_strong');     semilogy(ax, h(:,1), h(:,2), '--', 'Color', 'k',   'LineWidth', 2.0, 'DisplayName', 'strong walls');
h = H('decay_c1_strong_fsu0_r'); semilogy(ax, h(:,1), h(:,2), '-', 'Color', S.blue, 'LineWidth', 2.5, 'DisplayName', 'strong walls, fine scale not added to u');
P = readmatrix(fullfile(here, '..', 'output', 'nova', 'reference_linearized_paper', 're_1e+03_C_1.0.txt'));
semilogy(ax, P(:,1), P(:,3), 'k:', 'LineWidth', 2.0, 'DisplayName', 'monolithic, s = 1/2');
set(ax, 'YScale', 'log'); S.axes(ax); xlim(ax, [0 35]); ylim(ax, [1e-4 1e1]);
xlabel(ax, 'Time (t)'); ylabel(ax, 'Kinetic energy');
legend(ax, 'Location', 'southwest', 'Box', 'on', 'TextColor', S.ink, 'FontSize', 15);
title(ax, 's = 1/2, Courant number 1');
exportgraphics(fig, fullfile(here, '..', 'output', 'nova', 'Figure7_DecayInBox.png'), 'Resolution', 200, 'BackgroundColor', 'w');
