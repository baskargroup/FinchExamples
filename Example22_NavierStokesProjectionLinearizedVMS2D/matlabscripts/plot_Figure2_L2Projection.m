% Figure 2: the residual with and without the L2-projected viscous term (runs
% in output/nova/, copied from NOVA). Taylor-Green: kinetic energy in time on
% 32^2 and the velocity error against the mesh size; channel: pressure along
% the centreline on 128 x 32.
clc; close all; clear;
setenv('CDI_FS', '20');
S = plot_style();
here = fileparts(mfilename('fullpath'));
N = @(run, file) readmatrix(fullfile(here, '..', 'output', 'nova', run, file));
Re = 100; red = [213 94 0]/255; green = [0 114 178]/255;   % Okabe-Ito vermillion and blue (colour-blind safe)
conv = ~strcmp(getenv('NS_CONV'), '0');                     % NS_CONV=0 leaves the convergence panel out

fig = S.figure(1750 - 550*(~conv), 540);
tl = tiledlayout(fig, 1, 2 + conv, 'TileSpacing', 'compact', 'Padding', 'compact');

% Taylor-Green: kinetic energy
ax = nexttile(tl); hold(ax, 'on');
h0 = N('tgv_32', 'history.csv'); h1 = N('TGV2D_Re100_Convergence/TGV2D_Re100_CPU_S0P5_N32', 'history.csv');
t = linspace(0, 1, 200);
plot(ax, t, 0.25*exp(-16*pi^2*t/Re), 'k-', 'LineWidth', 1.5, 'DisplayName', 'exact');
plot(ax, h0(:,1), h0(:,2), '--', 'Color', red, 'LineWidth', 2.5, 'DisplayName', 'no viscous term');
plot(ax, h1(:,1), h1(:,2), '-.', 'Color', green, 'LineWidth', 2.5, 'DisplayName', 'L^2-projected term');
S.axes(ax); xlabel(ax, 'Time (t)'); ylabel(ax, 'Kinetic energy');
legend(ax, 'Location', 'northeast', 'Box', 'off', 'TextColor', S.ink);
title(ax, 'Taylor-Green 32^2: kinetic energy');

% Taylor-Green: velocity error against h
if conv
ax = nexttile(tl); hold(ax, 'on');
F = exp(-8*pi^2/Re); rel = @(e) e(3) / (F/sqrt(2));
n0 = [16 32 64 128]; r0 = {'tgv_16_none', 'tgv_32', 'TGV2D_N64_ViscousTerm/TGV2D_Re100_CPU_S0P5_N64_NoVisc', 'tgv_128'};
n1 = [16 32 64 128 256]; r1 = {'TGV2D_Re100_Convergence/TGV2D_Re100_CPU_S0P5_N16', 'TGV2D_Re100_Convergence/TGV2D_Re100_CPU_S0P5_N32', 'TGV2D_Re100_Convergence/TGV2D_Re100_CPU_S0P5_N64', 'TGV2D_Re100_Convergence/TGV2D_Re100_CPU_S0P5_N128', 'TGV2D_Re100_Convergence/TGV2D_Re100_GPU_S0P5_N256'};
e0 = cellfun(@(r) rel(N(r, 'error.csv')), r0); e1 = cellfun(@(r) rel(N(r, 'error.csv')), r1);
loglog(ax, 1./n0, e0, 'o--', 'Color', red, 'LineWidth', 2.5, 'MarkerSize', 10, 'MarkerFaceColor', red, 'DisplayName', 'no viscous term');
loglog(ax, 1./n1, e1, 's-', 'Color', green, 'LineWidth', 2.5, 'MarkerSize', 10, 'MarkerFaceColor', green, 'DisplayName', 'L^2-projected term');
hh = 1./[16 256];
loglog(ax, hh, 0.6*e0(1)*(hh/hh(1)).^1, 'k:', 'LineWidth', 1.5, 'DisplayName', 'slope 1');
loglog(ax, hh, 0.6*e1(1)*(hh/hh(1)).^2, 'k-', 'LineWidth', 1.0, 'DisplayName', 'slope 2');
set(ax, 'XScale', 'log', 'YScale', 'log'); S.axes(ax);
xlabel(ax, 'Mesh size (h)'); ylabel(ax, 'Relative velocity error (L^2)');
xlim(ax, [1/360 1/11]); xticks(ax, 1./[256 128 64 32 16]); xticklabels(ax, {'1/256', '1/128', '1/64', '1/32', '1/16'});
legend(ax, 'Location', 'southeast', 'Box', 'off', 'TextColor', S.ink);
title(ax, 'Taylor-Green: error at t = 1');
fprintf('rates without: %s\nrates with: %s\n', mat2str(log2(e0(1:end-1)./e0(2:end)), 3), mat2str(log2(e1(1:end-1)./e1(2:end)), 3));
end

% channel: pressure along the centreline, level set to zero at the outlet
ax = nexttile(tl); hold(ax, 'on');
p0 = N('channel_32', 'pressure_centerline.csv'); p1 = N('channel_32_v2', 'pressure_centerline.csv');
plot(ax, p0(:,1), p0(:,3), 'k-', 'LineWidth', 1.5, 'DisplayName', 'exact');
plot(ax, p0(:,1), p0(:,2) - p0(end,2), '--', 'Color', red, 'LineWidth', 2.5, 'DisplayName', 'no viscous term');
plot(ax, p1(:,1), p1(:,2) - p1(end,2), '-.', 'Color', green, 'LineWidth', 2.5, 'DisplayName', 'L^2-projected term');
S.axes(ax); xlabel(ax, 'Position (x), y = 0.5'); ylabel(ax, 'Pressure (p)');
legend(ax, 'Location', 'northeast', 'Box', 'off', 'TextColor', S.ink);
title(ax, 'Channel 128 x 32: pressure');
% the slide font (Computer Modern): LaTeX interpreter for all text, titles lifted off the axes
axs = findall(fig, 'Type', 'axes');
for a = axs'
    set(a, 'TickLabelInterpreter', 'latex', 'FontSize', 22);
    set([a.XLabel a.YLabel a.Title], 'Interpreter', 'latex', 'FontSize', 24);
    ttl = strrep(strrep(a.Title.String, '32^2', '$32^2$'), '128 x 32', '$128 \times 32$');
    a.Title.String = {ttl, ''};                 % the empty second line is the gap above the axes
    a.Title.FontWeight = 'normal';
end
lg = findall(fig, 'Type', 'legend');
for l = lg'
    l.Interpreter = 'latex'; l.FontSize = 20;
    l.String = strrep(l.String, 'L^2-projected term', '$L^2$-projected term');
end
exportgraphics(fig, fullfile(here, '..', 'output', 'nova', 'Figure2_L2Projection.png'), 'Resolution', 200, 'BackgroundColor', 'w');
fprintf('outlet pressure level: without %.4f, with %.4f\n', p0(end,2), p1(end,2));
