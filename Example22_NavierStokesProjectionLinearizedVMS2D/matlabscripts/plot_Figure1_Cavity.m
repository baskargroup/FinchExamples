% Figure 1 (case cavity): lid-driven cavity at the steady state. Velocity
% magnitude with streamlines, and the centreline velocities u(0.5, y) and
% v(x, 0.5) against Ghia, Ghia and Shin (1982), Re = 100.
clc; close all; clear;
setenv('CDI_CASE', 'cavity');
setenv('CDI_FS', '20');     % readable when the figure fills a slide
S = plot_style();
here = fileparts(mfilename('fullpath'));
Ut = S.load('ux_timeseries.csv'); Vt = S.load('uy_timeseries.csv'); t = S.load('snapshot_times.csv');
x = Ut(:,1); y = Ut(:,2); ux = Ut(:,end); uy = Vt(:,end);
[Xq, Yq] = meshgrid(linspace(0, 1, 201));
Fx = scatteredInterpolant(x, y, ux, 'linear', 'nearest'); Fy = scatteredInterpolant(x, y, uy, 'linear', 'nearest');
UX = Fx(Xq, Yq); UY = Fy(Xq, Yq);
cu = S.load('centerline_u.csv'); cv = S.load('centerline_v.csv');
% Ghia tables (position, then one column per Reynolds number; the first is Re = 100)
gref = fullfile(here, '..', 'output', 'nova', 'reference_ghia');
gu = readmatrix(fullfile(gref, 'ghia_vel_x.curve'), 'FileType', 'text', 'NumHeaderLines', 1);
gv = readmatrix(fullfile(gref, 'ghia_vel_y.curve'), 'FileType', 'text', 'NumHeaderLines', 1);

fig = S.figure(1700, 540);
tl = tiledlayout(fig, 1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
ax = nexttile(tl); hold(ax, 'on');
S.field(ax, Xq, Yq, hypot(UX, UY)); colormap(ax, S.cmap); clim(ax, [0 1]);
add_colorbar(ax, S, 'Velocity magnitude |u|');
hs = streamslice(ax, Xq, Yq, UX, UY, 1.5); set(hs, 'Color', 'w', 'LineWidth', 0.8);
style_field_axes(ax, S, 1, 1); xticks(ax, 0:0.5:1); yticks(ax, 0:0.5:1);
title(ax, sprintf('Velocity |u| and streamlines, t = %g', t(end)));

ax = nexttile(tl); hold(ax, 'on');
plot(ax, cu(:,2), cu(:,1), '-', 'Color', S.blue, 'LineWidth', 2, 'DisplayName', 'Finch');
plot(ax, gu(:,2), gu(:,1), 'o', 'Color', S.orange, 'MarkerSize', 9, 'LineWidth', 1.8, 'DisplayName', 'Ghia et al.');
S.axes(ax); xlabel(ax, 'Velocity (u), x = 0.5'); ylabel(ax, 'Position (y)');
legend(ax, 'Location', 'southeast', 'Box', 'off', 'TextColor', S.ink);
title(ax, 'u along the vertical centreline');

ax = nexttile(tl); hold(ax, 'on');
plot(ax, cv(:,1), cv(:,2), '-', 'Color', S.blue, 'LineWidth', 2, 'DisplayName', 'Finch');
plot(ax, gv(:,1), gv(:,2), 'o', 'Color', S.orange, 'MarkerSize', 9, 'LineWidth', 1.8, 'DisplayName', 'Ghia et al.');
S.axes(ax); xlabel(ax, 'Position (x), y = 0.5'); ylabel(ax, 'Velocity (v)');
legend(ax, 'Location', 'northeast', 'Box', 'off', 'TextColor', S.ink);
title(ax, 'v along the horizontal centreline');
S.save(fig, 'Figure1_Cavity.pdf');
fprintf('written: %s\n', S.file('Figure1_Cavity.pdf'));
