% Figure 9: 3D Taylor-Green vortex, Re = 1600: kinetic energy and dissipation
% rate for the two forms of the velocity correction (fine scale added to the
% corrected velocity, or kept out of it). tgv3d.csv columns: t*, E/E0,
% -dE/dt*/E0, 2 nu enstrophy/E0. Black: the spectral DNS reference, read from
% output/nova/reference_tgv/wang_2013_spectral.txt (t, E, -dE/dt, enstrophy;
% E0 = 1/8), when the file is there.
clc; close all; clear;
setenv('CDI_FS', '20');
S = plot_style();
here = fileparts(mfilename('fullpath'));
runs = {'TGV3D_Re1600/TGV3D_Re1600_GPU_S0P5_N64_DT0P049', 'tgv3d_96_re1600_a100', 'TGV3D_Re1600/TGV3D_Re1600_GPU_S0P5_N64_DT0P0049', 'tgv3d_48_re1600_fsu0', 'tgv3d_64_re1600_fsu0_gpu'};
names = {'in u, 64^3', 'in u, 96^3', 'in u, 64^3, \Deltat / 10', 'out of u, 48^3', 'out of u, 64^3'};
R = S.ramp(4); B = [0.80 0.25 0.20; 0.55 0.10 0.10; 0.95 0.55 0.35];
C = [B; R(3,:); R(4,:)]; ls = {'-', '-', '--', '-', '-'};
fig = S.figure(1500, 540);
tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
ax1 = nexttile(tl); hold(ax1, 'on'); ax2 = nexttile(tl); hold(ax2, 'on');
for k = 1:numel(runs)
    f = fullfile(here, '..', 'output', 'nova', runs{k}, 'tgv3d.csv');
    if ~isfile(f), continue; end
    d = readmatrix(f);
    plot(ax1, d(:,1), d(:,2), ls{k}, 'Color', C(k,:), 'LineWidth', 2.5, 'DisplayName', names{k});
    plot(ax2, d(:,1), d(:,3), ls{k}, 'Color', C(k,:), 'LineWidth', 2.5, 'DisplayName', names{k});
    fprintf('%s: E(end)/E0 = %.4f, peak -dE/dt = %.4f at t* = %.2f\n', runs{k}, d(end,2), max(d(:,3)), d(find(d(:,3) == max(d(:,3)), 1), 1));
end
ref = fullfile(here, '..', 'output', 'nova', 'reference_tgv', 'wang_2013_spectral.txt');
if isfile(ref)
    w = readmatrix(ref, 'FileType', 'text', 'NumHeaderLines', 1);
    plot(ax1, w(:,1), w(:,2)*8, 'k-', 'LineWidth', 2, 'DisplayName', 'Spectral DNS');
    plot(ax2, w(:,1), w(:,3)*8, 'k-', 'LineWidth', 2, 'DisplayName', 'Spectral DNS');
    fprintf('DNS: peak -dE/dt = %.4f at t* = %.2f, E(end)/E0 = %.4f\n', max(w(:,3))*8, w(find(w(:,3) == max(w(:,3)), 1), 1), w(end,2)*8);
end
S.axes(ax1); xlabel(ax1, 'Time (t U / L)'); ylabel(ax1, 'Kinetic energy (E / E_0)');
title(ax1, 'Kinetic energy'); xlim(ax1, [0 20]);
S.axes(ax2); xlabel(ax2, 'Time (t U / L)'); ylabel(ax2, 'Dissipation rate (-dE/dt)');
legend(ax2, 'Location', 'northeast', 'Box', 'off', 'TextColor', S.ink, 'FontSize', 15); title(ax2, 'Dissipation rate'); xlim(ax2, [0 20]);
exportgraphics(fig, fullfile(here, '..', 'output', 'nova', 'Figure9_TaylorGreen3D_Re1600.png'), 'Resolution', 200, 'BackgroundColor', 'w');
