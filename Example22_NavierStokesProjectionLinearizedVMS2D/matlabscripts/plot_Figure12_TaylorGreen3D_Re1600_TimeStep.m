% Figure 12: 3D Taylor-Green vortex, Re = 1600, 64^3, the note's form with the
% L2-projected viscous term: kinetic energy and dissipation rate for three
% time steps against the spectral DNS reference (wang_2013_spectral.txt in
% output/nova/reference_tgv: t, E, -dE/dt, enstrophy; E0 = 1/8).
clc; close all; clear;
setenv('CDI_FS', '22');
S = plot_style();
here = fileparts(mfilename('fullpath'));
nova = fullfile(here, '..', 'output', 'nova');
tgv = fullfile(nova, 'Main', 'TGV3D_Re1600');
runs = {'TGV3D_Re1600_GPU_S0P5_N64_DT0P1', 'TGV3D_Re1600_GPU_S0P5_N64_DT0P01', 'TGV3D_Re1600_GPU_S0P5_N64_DT0P001'};
names = {'$\mathit{Co} = 1$', '$\mathit{Co} = 0.1$', '$\mathit{Co} = 0.01$'};       % Courant number U dt/h, h = 2 pi L/64; dt = 0.1, 0.01, 0.001 L/U
C = [230 159 0; 0 158 115; 0 114 178]/255;            % Okabe-Ito: orange, bluish green, blue
fig = S.figure(1800, 600);
tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
ax1 = nexttile(tl); hold(ax1, 'on'); ax2 = nexttile(tl); hold(ax2, 'on');
for k = 1:numel(runs)
    f = fullfile(tgv, runs{k}, 'tgv3d.csv');
    if ~isfile(f), continue; end
    d = readmatrix(f);
    plot(ax1, d(:,1), d(:,2), '-', 'Color', C(k,:), 'LineWidth', 2.5, 'DisplayName', names{k});
    plot(ax2, d(:,1), d(:,3), '-', 'Color', C(k,:), 'LineWidth', 2.5, 'DisplayName', names{k});
    fprintf('%s: dt* = %.4g, E(end)/E0 = %.4f, peak -dE/dt = %.4f at t* = %.2f\n', runs{k}, d(3,1) - d(2,1), d(end,2), max(d(:,3)), d(find(d(:,3) == max(d(:,3)), 1), 1));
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
exportgraphics(fig, fullfile(tgv, 'TGV3D_Re1600_N64_CourantNumber.png'), 'Resolution', 200, 'BackgroundColor', 'w');
