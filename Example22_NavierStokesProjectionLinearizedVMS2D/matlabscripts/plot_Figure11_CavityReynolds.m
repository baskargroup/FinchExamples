% Figure 11: lid-driven cavity on 128 x 128 at several Reynolds numbers:
% centreline velocities against the tables of Ghia et al. (1982), read from
% output/nova/reference_ghia/ghia_vel_{x,y}.curve (columns: position, then
% Re = 100, 400, 1000, 3200, 5000, 7500, 10000). For each Reynolds number the
% first run found in the list `cands` is drawn.
clc; close all; clear;
setenv('CDI_FS', '20');
S = plot_style();
here = fileparts(mfilename('fullpath'));
nova = fullfile(here, '..', 'output', 'nova');
gu = readmatrix(fullfile(nova, 'reference_ghia', 'ghia_vel_x.curve'), 'FileType', 'text', 'NumHeaderLines', 1);
gv = readmatrix(fullfile(nova, 'reference_ghia', 'ghia_vel_y.curve'), 'FileType', 'text', 'NumHeaderLines', 1);
Res = [100 400 1000 3200 5000 7500 10000];
only = str2num(getenv('NS_RES')); if isempty(only), only = Res; end %#ok<ST2NM>
% NS_FORM=note: the runs of the note's form (fine scale in the corrected velocity,
% L2-projected viscous term); default: the runs without the fine scale in it
if strcmp(getenv('NS_FORM'), 'note')
    cands = @(Re) {sprintf('ldc_128_re%d_inu_gpu', Re), sprintf('cavity_128_re%d', Re), 'none', 'none', 'cavity_128_v2'};
else
    cands = @(Re) {sprintf('ldc_128_re%d_gpu', Re), sprintf('ldc_128_re%d_cpu', Re), ...
                   sprintf('cavity_128_re%d_fsu0', Re), sprintf('cavity_128_re%d', Re), 'cavity_128_v2'};
end
C = turbo(numel(Res) + 1); C = C(1:end-1, :)*0.9;
fig = S.figure(1500, 620);
tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
ax1 = nexttile(tl); hold(ax1, 'on'); ax2 = nexttile(tl); hold(ax2, 'on');
for k = 1:numel(Res)
    Re = Res(k); if ~ismember(Re, only), continue; end
    c = cands(Re); if Re ~= 100, c = c(1:4); end
    run = ''; for j = 1:numel(c), if isfile(fullfile(nova, c{j}, 'centerline_u.csv')), run = c{j}; break; end, end
    if isempty(run), fprintf('Re = %d: no run yet\n', Re); continue; end
    cu = readmatrix(fullfile(nova, run, 'centerline_u.csv')); cv = readmatrix(fullfile(nova, run, 'centerline_v.csv'));
    plot(ax1, cu(:,2), cu(:,1), '-', 'Color', C(k,:), 'LineWidth', 2.2, 'DisplayName', sprintf('Re = %d', Re));
    plot(ax1, gu(:,k+1), gu(:,1), 'o', 'Color', C(k,:), 'MarkerSize', 7, 'LineWidth', 1.5, 'HandleVisibility', 'off');
    plot(ax2, cv(:,1), cv(:,2), '-', 'Color', C(k,:), 'LineWidth', 2.2, 'DisplayName', sprintf('Re = %d', Re));
    plot(ax2, gv(:,1), gv(:,k+1), 'o', 'Color', C(k,:), 'MarkerSize', 7, 'LineWidth', 1.5, 'HandleVisibility', 'off');
    eu = max(abs(interp1(cu(:,1), cu(:,2), gu(:,1)) - gu(:,k+1))); ev = max(abs(interp1(cv(:,1), cv(:,2), gv(:,1)) - gv(:,k+1)));
    h = readmatrix(fullfile(nova, run, 'history.csv'));
    fprintf('Re = %5d  %-26s max diff from Ghia: u %.4f, v %.4f;  u min %.4f, v min %.4f, v max %.4f;  last ||du||/dt %.2e at t = %g\n', ...
            Re, run, eu, ev, min(cu(:,2)), min(cv(:,2)), max(cv(:,2)), h(end,4), h(end,1));
end
plot(ax1, nan, nan, 'ko', 'MarkerSize', 7, 'LineWidth', 1.5, 'DisplayName', 'Ghia et al.');
S.axes(ax1); xlabel(ax1, 'Velocity (u_x) at x = 0.5'); ylabel(ax1, 'Position (y)'); title(ax1, 'Vertical centreline');
legend(ax1, 'Location', 'southeast', 'Box', 'off', 'TextColor', S.ink, 'FontSize', 15);
S.axes(ax2); xlabel(ax2, 'Position (x)'); ylabel(ax2, 'Velocity (u_y) at y = 0.5'); title(ax2, 'Horizontal centreline');
exportgraphics(fig, fullfile(nova, 'Figure11_CavityReynolds.png'), 'Resolution', 200, 'BackgroundColor', 'w');
