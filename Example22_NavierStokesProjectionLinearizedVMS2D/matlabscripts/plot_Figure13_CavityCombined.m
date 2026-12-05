% Figure 13: lid-driven cavity on 128 x 128 (the note's form with the
% L2-projected viscous term): velocity magnitude with streamlines at
% Re = 1000, and the centreline velocities at Re = 100, 400, 1000 against
% Ghia et al. (1982), read from output/nova/reference_ghia/ghia_vel_{x,y}.curve.
clc; close all; clear;
setenv('CDI_FS', '22');
S = plot_style();
here = fileparts(mfilename('fullpath'));
nova = fullfile(here, '..', 'output', 'nova');
gu = readmatrix(fullfile(nova, 'reference_ghia', 'ghia_vel_x.curve'), 'FileType', 'text', 'NumHeaderLines', 1);
gv = readmatrix(fullfile(nova, 'reference_ghia', 'ghia_vel_y.curve'), 'FileType', 'text', 'NumHeaderLines', 1);
Res = [100 400 1000]; col = [2 3 4];                    % columns of the Ghia tables
runs = {'cavity_128_v2', 'cavity_128_re400', 'cavity_128_re1000'};
C = [0 114 178; 0 158 115; 213 94 0]/255;               % Okabe-Ito: blue, bluish green, vermillion

fig = S.figure(1800, 600);
tl = tiledlayout(fig, 1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
ax = nexttile(tl); hold(ax, 'on');
Ut = readmatrix(fullfile(nova, runs{3}, 'ux_timeseries.csv')); Vt = readmatrix(fullfile(nova, runs{3}, 'uy_timeseries.csv'));
[Xq, Yq] = meshgrid(linspace(0, 1, 257));
Fx = scatteredInterpolant(Ut(:,1), Ut(:,2), Ut(:,end), 'linear', 'nearest'); Fy = scatteredInterpolant(Ut(:,1), Ut(:,2), Vt(:,end), 'linear', 'nearest');
UX = Fx(Xq, Yq); UY = Fy(Xq, Yq);
S.field(ax, Xq, Yq, hypot(UX, UY)); colormap(ax, S.cmap); clim(ax, [0 1]);
cb = add_colorbar(ax, S, 'Velocity magnitude');
hs = streamslice(ax, Xq, Yq, UX, UY, 1.5); set(hs, 'Color', 'w', 'LineWidth', 0.8);
style_field_axes(ax, S, 1, 1); xticks(ax, 0:0.5:1); yticks(ax, 0:0.5:1); grid(ax, 'off');
xlabel(ax, 'x'); ylabel(ax, 'y'); title(ax, 'Velocity magnitude, $Re = 1000$');

ax1 = nexttile(tl); hold(ax1, 'on'); ax2 = nexttile(tl); hold(ax2, 'on');
for k = 1:numel(Res)
    cu = readmatrix(fullfile(nova, runs{k}, 'centerline_u.csv')); cv = readmatrix(fullfile(nova, runs{k}, 'centerline_v.csv'));
    plot(ax1, cu(:,2), cu(:,1), '-', 'Color', C(k,:), 'LineWidth', 2.4, 'DisplayName', sprintf('$Re = %d$', Res(k)));
    plot(ax1, gu(:,col(k)), gu(:,1), 'o', 'Color', C(k,:), 'MarkerSize', 8, 'LineWidth', 1.6, 'HandleVisibility', 'off');
    plot(ax2, cv(:,1), cv(:,2), '-', 'Color', C(k,:), 'LineWidth', 2.4, 'DisplayName', sprintf('$Re = %d$', Res(k)));
    plot(ax2, gv(:,1), gv(:,col(k)), 'o', 'Color', C(k,:), 'MarkerSize', 8, 'LineWidth', 1.6, 'HandleVisibility', 'off');
end
plot(ax1, nan, nan, 'ko', 'MarkerSize', 8, 'LineWidth', 1.6, 'DisplayName', 'Ghia et al.');
S.axes(ax1); xlabel(ax1, '$u_x$ at $x = 0.5$'); ylabel(ax1, 'y'); title(ax1, 'Vertical centreline');
lg = legend(ax1, 'Location', 'southeast', 'Box', 'off', 'TextColor', S.ink);
if strcmp(getenv('NS_LEGEND'), '0'), lg.Visible = 'off'; end     % NS_LEGEND=0: the legend is drawn on the slide
S.axes(ax2); xlabel(ax2, 'x'); ylabel(ax2, '$u_y$ at $y = 0.5$'); title(ax2, 'Horizontal centreline');

% the slide font (Computer Modern): LaTeX interpreter for all text, titles lifted off the axes
for a = [ax ax1 ax2]
    set(a, 'TickLabelInterpreter', 'latex', 'FontSize', 22);
    set([a.XLabel a.YLabel a.Title], 'Interpreter', 'latex', 'FontSize', 24);
    a.Title.String = {a.Title.String, ''}; a.Title.FontWeight = 'normal';
end
set([ax.XLabel ax.YLabel ax1.YLabel ax2.XLabel], {'String'}, {'$x$'; '$y$'; '$y$'; '$x$'});
lg.Interpreter = 'latex'; lg.FontSize = 20;
cb.TickLabelInterpreter = 'latex'; cb.Label.Interpreter = 'latex'; cb.Label.FontSize = 22; cb.FontSize = 20;
exportgraphics(fig, fullfile(nova, 'Figure13_CavityCombined.png'), 'Resolution', 200, 'BackgroundColor', 'w');
