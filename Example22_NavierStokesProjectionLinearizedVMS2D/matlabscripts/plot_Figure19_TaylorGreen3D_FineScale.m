% Figure 19: 3D Taylor-Green vortex, Re = 1600, 64^3 and 96^3 (one figure each), time step 0.001: kinetic
% energy and dissipation rate of the present method (corrected velocity decomposed
% into coarse and fine scales, NS_FSU = 0) and of the form without that
% decomposition (NS_FSU = 1) against the spectral DNS reference
% (output/nova/reference_tgv/wang_2013_spectral.txt: t, E, -dE/dt, enstrophy; E0 = 1/8).
clc; close all; clear;
setenv('CDI_FS', '22');
S = plot_style();
here = fileparts(mfilename('fullpath'));
nova = fullfile(here, '..', 'output', 'nova');
study = fullfile(nova, 'PaperStudies', 'FineScaleInCorrectedVelocity');
for N = [64 96]
run = sprintf('TGV3D_Re1600_GPU_S0P5_N%d_DT0P001', N);
runs = {fullfile(nova, 'Main', 'TGV3D_Re1600', run), fullfile(study, run)};
names = {'Present method', 'Not decomposed'};
C = [0 114 178; 213 94 0]/255;            % Okabe-Ito: blue, vermillion
fig = S.figure(1800, 600); clf(fig);
tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
ax1 = nexttile(tl); hold(ax1, 'on'); ax2 = nexttile(tl); hold(ax2, 'on');
for k = 1:numel(runs)
    f = fullfile(runs{k}, 'tgv3d.csv');
    if ~isfile(f), continue; end
    d = readmatrix(f);
    plot(ax1, d(:,1), d(:,2), '-', 'Color', C(k,:), 'LineWidth', 2.5, 'DisplayName', names{k});
    plot(ax2, d(:,1), d(:,3), '-', 'Color', C(k,:), 'LineWidth', 2.5, 'DisplayName', names{k});
    fprintf('N = %d, %s: dt* = %.4g, E(end)/E0 = %.4f, peak -dE/dt = %.4f at t* = %.2f\n', N, names{k}, d(3,1) - d(2,1), d(end,2), max(d(:,3)), d(find(d(:,3) == max(d(:,3)), 1), 1));
end
ref = fullfile(nova, 'reference_tgv', 'wang_2013_spectral.txt');
if isfile(ref)
    w = readmatrix(ref, 'FileType', 'text', 'NumHeaderLines', 1);
    plot(ax1, w(:,1), w(:,2)*8, 'k--', 'LineWidth', 2, 'DisplayName', 'Spectral DNS');
    plot(ax2, w(:,1), w(:,3)*8, 'k--', 'LineWidth', 2, 'DisplayName', 'Spectral DNS');
end
S.axes(ax1); xlabel(ax1, 'Time ($t\,U/L$)'); ylabel(ax1, 'Kinetic energy ($E/E_0$)'); title(ax1, 'Kinetic energy'); xlim(ax1, [0 20]);
S.axes(ax2); xlabel(ax2, 'Time ($t\,U/L$)'); ylabel(ax2, 'Dissipation rate $(-\mathrm{d}E/\mathrm{d}t)$'); title(ax2, 'Dissipation rate'); xlim(ax2, [0 20]);
lg = [legend(ax1, 'Location', 'northeast', 'Box', 'off', 'TextColor', S.ink), legend(ax2, 'Location', 'northeast', 'Box', 'off', 'TextColor', S.ink)];
for a = [ax1 ax2]
    set(a, 'TickLabelInterpreter', 'latex', 'FontSize', 22);
    set([a.XLabel a.YLabel a.Title], 'Interpreter', 'latex', 'FontSize', 24);
    a.Title.String = {a.Title.String, ''}; a.Title.FontWeight = 'normal';
end
set(lg, 'Interpreter', 'latex', 'FontSize', 22);
exportgraphics(fig, fullfile(study, sprintf('TGV3D_Re1600_N%d_FineScale.png', N)), 'Resolution', 200, 'BackgroundColor', 'w');
end
