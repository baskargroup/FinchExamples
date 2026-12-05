% Figure 10: channel flow, Re = 100, 128 x 32, steady state: fields of the
% streamwise velocity and the pressure, the velocity profile at x = 3 and the
% pressure on the centreline against the exact Poiseuille solution.
clc; close all; clear;
setenv('CDI_FS', '18');
S = plot_style();
here = fileparts(mfilename('fullpath'));
d = fullfile(here, '..', 'output', 'nova', 'channel_32_v2');
U = readmatrix(fullfile(d, 'ux_timeseries.csv')); P = readmatrix(fullfile(d, 'p_timeseries.csv'));
x = U(:,1); y = U(:,2); xs = unique(round(x, 9)); ys = unique(round(y, 9));
[~, i] = ismember(round(x, 9), xs); [~, j] = ismember(round(y, 9), ys);
idx = sub2ind([numel(ys) numel(xs)], j, i); [X, Y] = meshgrid(xs, ys);
UX = nan(size(X)); UX(idx) = U(:,end); PP = nan(size(X)); PP(idx) = P(:,end);
prof = readmatrix(fullfile(d, 'profile_x3.csv')); pc = readmatrix(fullfile(d, 'pressure_centerline.csv'));
fig = S.figure(1750, 800);
tl = tiledlayout(fig, 2, 5, 'TileSpacing', 'compact', 'Padding', 'compact');
ax = nexttile(tl, 1, [1 3]); hold(ax, 'on');
S.field(ax, X, Y, UX); colormap(ax, S.cmap); clim(ax, [0 1]);
style_field_axes(ax, S, 4, 1); xticks(ax, 0:1:4); yticks(ax, 0:0.5:1); grid(ax, 'off'); title(ax, 'Streamwise velocity');
cb1 = add_colorbar(ax, S, '$u_x$');
ax = nexttile(tl, 6, [1 3]); hold(ax, 'on');
S.field(ax, X, Y, PP); colormap(ax, S.cmap);
style_field_axes(ax, S, 4, 1); xticks(ax, 0:1:4); yticks(ax, 0:0.5:1); grid(ax, 'off'); title(ax, 'Pressure');
cb2 = add_colorbar(ax, S, '$p$');
ax = nexttile(tl, 4, [1 2]); hold(ax, 'on');
plot(ax, prof(:,3), prof(:,1), 'k-', 'LineWidth', 2, 'DisplayName', 'Exact');
plot(ax, prof(:,2), prof(:,1), 'o', 'Color', [0 114 178]/255, 'MarkerSize', 8, 'LineWidth', 1.8, 'DisplayName', 'Computed');
S.axes(ax); xlabel(ax, '$u_x$ at $x = 3$'); ylabel(ax, '$y$'); title(ax, 'Velocity profile');
legend(ax, 'Location', 'west', 'Box', 'off', 'TextColor', S.ink);
ax = nexttile(tl, 9, [1 2]); hold(ax, 'on');
plot(ax, pc(:,1), pc(:,3), 'k-', 'LineWidth', 2, 'DisplayName', 'Exact');
k = 1:4:size(pc, 1);
plot(ax, pc(k,1), pc(k,2), 'o', 'Color', [0 114 178]/255, 'MarkerSize', 8, 'LineWidth', 1.8, 'DisplayName', 'Computed');
S.axes(ax); xlabel(ax, '$x$'); ylabel(ax, '$p$ at $y = 0.5$'); title(ax, 'Centreline pressure');
legend(ax, 'Location', 'northeast', 'Box', 'off', 'TextColor', S.ink);
fprintf('max |u - exact| at x = 3: %.4g; max |p - exact| on the centreline: %.4g\n', max(abs(prof(:,2) - prof(:,3))), max(abs(pc(:,2) - pc(:,3))));
% the slide font (Computer Modern): LaTeX interpreter for all text, titles lifted off the axes
axs = findall(fig, 'Type', 'axes');
for a = axs'
    set(a, 'TickLabelInterpreter', 'latex', 'FontSize', 20);
    set([a.XLabel a.YLabel a.Title], 'Interpreter', 'latex', 'FontSize', 22);
    if strcmp(a.XLabel.String, 'Position (x)'), a.XLabel.String = '$x$'; a.YLabel.String = '$y$'; end
    a.Title.String = {a.Title.String, ''}; a.Title.FontWeight = 'normal';
end
set(findall(fig, 'Type', 'legend'), 'Interpreter', 'latex', 'FontSize', 19);
for cb = [cb1 cb2], cb.TickLabelInterpreter = 'latex'; cb.Label.Interpreter = 'latex'; cb.Label.FontSize = 22; cb.FontSize = 19; end
exportgraphics(fig, fullfile(here, '..', 'output', 'nova', 'Figure10_Channel.png'), 'Resolution', 200, 'BackgroundColor', 'w');
