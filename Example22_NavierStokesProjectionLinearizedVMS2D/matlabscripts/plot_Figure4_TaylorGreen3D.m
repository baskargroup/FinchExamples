% Figure 4: 3D Taylor-Green vortex, Re = 100: kinetic energy and dissipation
% rate in time on 16^3, 32^3, 64^3 (and 96^3 when present). tgv3d.csv columns:
% t*, E/E0, -dE/dt*/E0, 2 nu enstrophy/E0.
clc; close all; clear;
setenv('CDI_FS', '22');
S = plot_style();
here = fileparts(mfilename('fullpath'));
runs = {'TGV3D_Re100_Convergence/TGV3D_Re100_GPU_S0P5_N16', 'TGV3D_Re100_Convergence/TGV3D_Re100_GPU_S0P5_N32', 'TGV3D_Re100_Convergence/TGV3D_Re100_GPU_S0P5_N64', 'TGV3D_Re100_Convergence/TGV3D_Re100_GPU_S0P5_N96'}; names = {'$16^3$', '$32^3$', '$64^3$', '$96^3$'};
keep = cellfun(@(r) isfile(fullfile(here, '..', 'output', 'nova', r, 'tgv3d.csv')), runs);
runs = runs(keep); names = names(keep);
C = [230 159 0; 0 158 115; 0 114 178; 213 94 0]/255;      % Okabe-Ito: orange, bluish green, blue, vermillion
fig = S.figure(1900, 500);
tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
ax1 = nexttile(tl); hold(ax1, 'on'); ax2 = nexttile(tl); hold(ax2, 'on');
for k = 1:numel(runs)
    d = readmatrix(fullfile(here, '..', 'output', 'nova', runs{k}, 'tgv3d.csv'));
    plot(ax1, d(:,1), d(:,2), '-', 'Color', C(k,:), 'LineWidth', 2.5, 'DisplayName', names{k});
    plot(ax2, d(:,1), d(:,3), '-', 'Color', C(k,:), 'LineWidth', 2.5, 'HandleVisibility', 'off');
    plot(ax2, d(:,1), d(:,4), '--', 'Color', C(k,:), 'LineWidth', 2.0, 'HandleVisibility', 'off');
    fprintf('%s: E(end)/E0 = %.5f, peak -dE/dt = %.5f at t* = %.2f, peak enstrophy-based = %.5f\n', runs{k}, d(end,2), max(d(:,3)), d(find(d(:,3) == max(d(:,3)), 1), 1), max(d(:,4)));
end
plot(ax2, nan, nan, 'k-', 'LineWidth', 2.5, 'DisplayName', '$-\mathrm{d}E/\mathrm{d}t$');
plot(ax2, nan, nan, 'k--', 'LineWidth', 2.0, 'DisplayName', '$2\nu \times$ enstrophy');
S.axes(ax1); xlabel(ax1, 'Time $t\,U/L$'); ylabel(ax1, 'Kinetic energy $E/E_0$'); title(ax1, 'Kinetic energy'); xlim(ax1, [0 10]);
S.axes(ax2); xlabel(ax2, 'Time $t\,U/L$'); ylabel(ax2, 'Dissipation rate'); title(ax2, 'Dissipation rate'); xlim(ax2, [0 10]);
l1 = legend(ax1, 'Location', 'eastoutside', 'Box', 'off', 'TextColor', S.ink);
l2 = legend(ax2, 'Location', 'eastoutside', 'Box', 'off', 'TextColor', S.ink);
for a = [ax1 ax2]
    set(a, 'TickLabelInterpreter', 'latex', 'FontSize', 22);
    set([a.XLabel a.YLabel a.Title], 'Interpreter', 'latex', 'FontSize', 24);
    a.Title.String = {a.Title.String, ''}; a.Title.FontWeight = 'normal';
end
set([l1 l2], 'Interpreter', 'latex', 'FontSize', 22);
exportgraphics(fig, fullfile(here, '..', 'output', 'nova', 'Figure4_TaylorGreen3D.png'), 'Resolution', 200, 'BackgroundColor', 'w');
