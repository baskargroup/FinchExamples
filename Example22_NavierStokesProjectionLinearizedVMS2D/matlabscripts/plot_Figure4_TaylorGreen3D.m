% Figure 4: 3D Taylor-Green vortex, Re = 100: kinetic energy and dissipation
% rate in time on 16^3, 32^3, 64^3 (and 96^3 when present). tgv3d.csv columns:
% t*, E/E0, -dE/dt*/E0, 2 nu enstrophy/E0.
clc; close all; clear;
setenv('CDI_FS', '20');
S = plot_style();
here = fileparts(mfilename('fullpath'));
runs = {'tgv3d_16_gpu2', 'tgv3d_32_gpu2', 'tgv3d_64_gpu2', 'tgv3d_96_gpu2'}; names = {'16^3', '32^3', '64^3', '96^3'};
keep = cellfun(@(r) isfile(fullfile(here, '..', 'output', 'nova', r, 'tgv3d.csv')), runs);
runs = runs(keep); names = names(keep); C = S.ramp(numel(runs) + 1); C = C(2:end, :);
fig = S.figure(1500, 540);
tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
ax1 = nexttile(tl); hold(ax1, 'on'); ax2 = nexttile(tl); hold(ax2, 'on');
for k = 1:numel(runs)
    d = readmatrix(fullfile(here, '..', 'output', 'nova', runs{k}, 'tgv3d.csv'));
    plot(ax1, d(:,1), d(:,2), '-', 'Color', C(k,:), 'LineWidth', 2.5, 'DisplayName', names{k});
    plot(ax2, d(:,1), d(:,3), '-', 'Color', C(k,:), 'LineWidth', 2.5, 'DisplayName', names{k});
    plot(ax2, d(:,1), d(:,4), '--', 'Color', C(k,:), 'LineWidth', 1.8, 'HandleVisibility', 'off');
    fprintf('%s: E(end)/E0 = %.5f, peak -dE/dt = %.5f at t* = %.2f, peak enstrophy-based = %.5f\n', runs{k}, d(end,2), max(d(:,3)), d(find(d(:,3) == max(d(:,3)), 1), 1), max(d(:,4)));
end
S.axes(ax1); xlabel(ax1, 'Time (t U / L)'); ylabel(ax1, 'Kinetic energy (E / E_0)');
legend(ax1, 'Location', 'northeast', 'Box', 'off', 'TextColor', S.ink); title(ax1, 'Kinetic energy'); xlim(ax1, [0 10]);
S.axes(ax2); xlabel(ax2, 'Time (t U / L)'); ylabel(ax2, 'Dissipation rate');
legend(ax2, 'Location', 'northwest', 'Box', 'off', 'TextColor', S.ink); title(ax2, 'Dissipation: -dE/dt (solid), 2\nu \times enstrophy (dashed)'); xlim(ax2, [0 10]);
exportgraphics(fig, fullfile(here, '..', 'output', 'nova', 'Figure4_TaylorGreen3D.png'), 'Resolution', 200, 'BackgroundColor', 'w');
