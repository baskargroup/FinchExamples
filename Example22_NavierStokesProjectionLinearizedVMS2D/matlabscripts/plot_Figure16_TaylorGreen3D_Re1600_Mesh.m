% Figure 16: 3D Taylor-Green vortex, Re = 1600, time step 0.001 (the step of the
% projection paper): kinetic energy and dissipation rate on 64^3, 96^3 (and
% 128^3 when the run is there) against the spectral DNS reference
% (output/nova/reference_tgv/wang_2013_spectral.txt: t, E, -dE/dt, enstrophy; E0 = 1/8).
clc; close all; clear;
setenv('CDI_FS', '22');
S = plot_style();
here = fileparts(mfilename('fullpath'));
nova = fullfile(here, '..', 'output', 'nova');
n = [64 96 128]; names = {'$64^3$', '$96^3$', '$128^3$'};
C = [230 159 0; 0 158 115; 0 114 178]/255;            % Okabe-Ito: orange, bluish green, blue
fig = S.figure(1800, 600);
tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
ax1 = nexttile(tl); hold(ax1, 'on'); ax2 = nexttile(tl); hold(ax2, 'on');
for k = 1:numel(n)
    f = fullfile(nova, 'Main', 'TGV3D_Re1600', sprintf('TGV3D_Re1600_GPU_S0P5_N%d_DT0P001', n(k)), 'tgv3d.csv');
    if ~isfile(f), continue; end
    d = readmatrix(f);
    plot(ax1, d(:,1), d(:,2), '-', 'Color', C(k,:), 'LineWidth', 2.5, 'DisplayName', names{k});
    plot(ax2, d(:,1), d(:,3), '-', 'Color', C(k,:), 'LineWidth', 2.5, 'DisplayName', names{k});
    fprintf('%d^3: E(end)/E0 = %.4f, peak -dE/dt = %.4f at t* = %.2f\n', n(k), d(end,2), max(d(:,3)), d(find(d(:,3) == max(d(:,3)), 1), 1));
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
exportgraphics(fig, fullfile(nova, 'Main', 'TGV3D_Re1600', 'TGV3D_Re1600_MeshRefinement.png'), 'Resolution', 200, 'BackgroundColor', 'w');
