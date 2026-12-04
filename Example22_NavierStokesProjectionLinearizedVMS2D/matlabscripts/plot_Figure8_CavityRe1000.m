% Figure 8: lid-driven cavity at Re = 1000 on 64^2: centreline velocities with
% and without the VMS stabilization (and 128^2 with it, when the run is there).
% Horizontal/vertical marks: the extrema of Ghia et al. (1982) for Re = 1000.
clc; close all; clear;
setenv('CDI_FS', '20');
S = plot_style();
here = fileparts(mfilename('fullpath'));
R = @(run, f) readmatrix(fullfile(here, '..', 'output', 'nova', run, f));
has = @(run) isfile(fullfile(here, '..', 'output', 'nova', run, 'centerline_u.csv'));
red = [0.69 0 0];
runs = {'cavity_64_re1000_novms', 'cavity_64_re1000', 'cavity_128_re1000'};
names = {'64^2, no stabilization', '64^2, VMS', '128^2, VMS'}; cols = {red, S.blue, [0 0 0]}; sty = {'--', '-', '-.'};
fig = S.figure(1300, 560);
tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
ax1 = nexttile(tl); hold(ax1, 'on'); ax2 = nexttile(tl); hold(ax2, 'on');
for k = 1:numel(runs)
    if ~has(runs{k}), continue; end
    cu = R(runs{k}, 'centerline_u.csv'); cv = R(runs{k}, 'centerline_v.csv');
    plot(ax1, cu(:,2), cu(:,1), sty{k}, 'Color', cols{k}, 'LineWidth', 2.2, 'DisplayName', names{k});
    plot(ax2, cv(:,1), cv(:,2), sty{k}, 'Color', cols{k}, 'LineWidth', 2.2, 'DisplayName', names{k});
    fprintf('%s: u min %.4f, v min %.4f, v max %.4f\n', runs{k}, min(cu(:,2)), min(cv(:,2)), max(cv(:,2)));
end
xline(ax1, -0.38289, ':', 'Color', S.orange, 'LineWidth', 2, 'DisplayName', 'Ghia et al., minimum');
yline(ax2, -0.51550, ':', 'Color', S.orange, 'LineWidth', 2, 'DisplayName', 'Ghia et al., extrema');
yline(ax2, 0.37095, ':', 'Color', S.orange, 'LineWidth', 2, 'HandleVisibility', 'off');
S.axes(ax1); xlabel(ax1, 'Velocity (u), x = 0.5'); ylabel(ax1, 'Position (y)'); xlim(ax1, [-0.7 1]);
legend(ax1, 'Location', 'southeast', 'Box', 'off', 'TextColor', S.ink); title(ax1, 'u along the vertical centreline');
S.axes(ax2); xlabel(ax2, 'Position (x), y = 0.5'); ylabel(ax2, 'Velocity (v)'); ylim(ax2, [-0.7 0.7]);
title(ax2, 'v along the horizontal centreline');
exportgraphics(fig, fullfile(here, '..', 'output', 'nova', 'Figure8_CavityRe1000.png'), 'Resolution', 200, 'BackgroundColor', 'w');
