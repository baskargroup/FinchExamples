% Figure 17: lid-driven cavity on the graded 128 x 128 mesh at one Reynolds number (NS_RE, default 100),
% for the three forms of the convective term, s = 0, 1/2, 1:
%   top row     velocity magnitude with streamlines at the final time, one panel per s that has a result
%   bottom row  centreline velocities against Ghia et al. (1982), read from
%               output/nova/reference_ghia/ghia_vel_{x,y}.curve
% Runs: output/nova/Main/LDC/LDC_Re<Re>_GPU_{S0,S0P5,S1}_N128_Graded. A run without results (the solver did
% not converge) is left out. The line plots have the same axis limits at every Re.
% Writes output/nova/Main/LDC/LDC_Re<Re>_N128_Graded.png.
%   NS_RE=400 /Applications/MATLAB_R2025b.app/bin/matlab -batch "cd matlabscripts; plot_Figure17_CavityReynoldsForms"
clc; close all; clear;
setenv('CDI_FS', '20');
S = plot_style();
here = fileparts(mfilename('fullpath'));
nova = fullfile(here, '..', 'output', 'nova');
ldc = fullfile(nova, 'Main', 'LDC');
runname = @(Re, t) sprintf('LDC_Re%d_GPU_%s_N128_Graded', Re, t);
Re = str2double(getenv('NS_RE')); if isnan(Re), Re = 100; end
gu = readmatrix(fullfile(nova, 'reference_ghia', 'ghia_vel_x.curve'), 'FileType', 'text', 'NumHeaderLines', 1);
gv = readmatrix(fullfile(nova, 'reference_ghia', 'ghia_vel_y.curve'), 'FileType', 'text', 'NumHeaderLines', 1);
col = 1 + find([100 400 1000 3200 5000 7500 10000] == Re);          % column of the Ghia tables
tags  = {'S0', 'S0P5', 'S1'};
names = {'$s = 0$', '$s = 1/2$', '$s = 1$'};
C  = [0 114 178; 213 94 0; 0 158 115]/255;                         % Okabe-Ito: blue, vermillion, bluish green
ls = {'-', '--', ':'}; lw = [4.5 3.2 3.2];                          % the curves overlap: thick solid under dashed under dotted

have = cellfun(@(t) isfile(fullfile(ldc, runname(Re, t), 'centerline_u.csv')), tags);
for k = find(~have), fprintf('Re = %d, %s: no result\n', Re, tags{k}); end
idx = find(have); n = numel(idx);
% field panels: three fill the row, two sit in the middle; the line plots fill the width
fig = S.figure(1800, 900); if n == 3, pos = [1 3 5]; else, pos = [2 4]; end
outer = tiledlayout(fig, 2, 1, 'TileSpacing', 'compact', 'Padding', 'compact');
top = tiledlayout(outer, 1, 6, 'TileSpacing', 'compact', 'Padding', 'tight'); top.Layout.Tile = 1;
bot = tiledlayout(outer, 1, 2, 'TileSpacing', 'compact', 'Padding', 'tight'); bot.Layout.Tile = 2;
ax1 = nexttile(bot); hold(ax1, 'on'); ax2 = nexttile(bot); hold(ax2, 'on');
[Xq, Yq] = meshgrid(linspace(0, 1, 257));
axs = gobjects(1, n);
for m = 1:n
    k = idx(m);
    run = fullfile(ldc, runname(Re, tags{k}));
    ax = nexttile(top, pos(m), [1 2]); hold(ax, 'on'); axs(m) = ax;
    Ut = readmatrix(fullfile(run, 'ux_timeseries.csv')); Vt = readmatrix(fullfile(run, 'uy_timeseries.csv'));
    Fx = scatteredInterpolant(Ut(:,1), Ut(:,2), Ut(:,end), 'linear', 'nearest');
    Fy = scatteredInterpolant(Ut(:,1), Ut(:,2), Vt(:,end), 'linear', 'nearest');
    UX = Fx(Xq, Yq); UY = Fy(Xq, Yq);
    S.field(ax, Xq, Yq, hypot(UX, UY)); colormap(ax, S.cmap); clim(ax, [0 1]);
    hs = streamslice(ax, Xq, Yq, UX, UY, 1.5); set(hs, 'Color', 'w', 'LineWidth', 0.8);
    cu = readmatrix(fullfile(run, 'centerline_u.csv')); cv = readmatrix(fullfile(run, 'centerline_v.csv'));
    plot(ax1, cu(:,2), cu(:,1), ls{k}, 'Color', C(k,:), 'LineWidth', lw(k), 'DisplayName', names{k});
    plot(ax2, cv(:,1), cv(:,2), ls{k}, 'Color', C(k,:), 'LineWidth', lw(k), 'DisplayName', names{k});
    eu = max(abs(interp1(cu(:,1), cu(:,2), gu(:,1)) - gu(:,col))); ev = max(abs(interp1(cv(:,1), cv(:,2), gv(:,1)) - gv(:,col)));
    fprintf('Re = %d, %s: max difference from Ghia  u %.4f  v %.4f\n', Re, tags{k}, eu, ev);
    style_field_axes(ax, S, 1, 1); xticks(ax, 0:0.5:1); yticks(ax, 0:0.5:1); grid(ax, 'off');
    xlabel(ax, '$x$'); ylabel(ax, '$y$'); title(ax, names{k});
end
cb = colorbar(axs(end)); if n == 3, cb.Layout.Tile = 'east'; end   % two panels: next to the last one
cb.Label.String = 'Velocity magnitude';
cb.Label.Color = S.ink; cb.Color = S.ink2; cb.TickDirection = 'in';
plot(ax1, gu(:,col), gu(:,1), 'ko', 'MarkerSize', 9, 'LineWidth', 1.8, 'DisplayName', 'Ghia et al.');
plot(ax2, gv(:,1), gv(:,col), 'ko', 'MarkerSize', 9, 'LineWidth', 1.8, 'DisplayName', 'Ghia et al.');
S.axes(ax1); xlabel(ax1, '$u_x$ ($x = 0.5$)'); ylabel(ax1, '$y$');
S.axes(ax2); xlabel(ax2, '$x$'); ylabel(ax2, '$u_y$ ($y = 0.5$)');
xlim(ax1, [-0.5 1]); ylim(ax1, [0 1]); xlim(ax2, [0 1]); ylim(ax2, [-0.6 0.5]);   % the same limits at every Re
lg = legend(ax1, 'Location', 'southeast', 'Box', 'off', 'TextColor', S.ink);
lg2 = legend(ax2, 'Location', 'southwest', 'Box', 'off', 'TextColor', S.ink);

% the slide font (Computer Modern): LaTeX interpreter for all text
for a = [axs ax1 ax2]
    set(a, 'TickLabelInterpreter', 'latex', 'FontSize', 20);
    set([a.XLabel a.YLabel a.Title], 'Interpreter', 'latex', 'FontSize', 22);
    a.Title.FontWeight = 'normal';
end
set([lg lg2], 'Interpreter', 'latex', 'FontSize', 20);
cb.TickLabelInterpreter = 'latex'; cb.Label.Interpreter = 'latex'; cb.Label.FontSize = 22; cb.FontSize = 20;
exportgraphics(fig, fullfile(ldc, sprintf('LDC_Re%d_N128_Graded.png', Re)), 'Resolution', 200, 'BackgroundColor', 'w');
