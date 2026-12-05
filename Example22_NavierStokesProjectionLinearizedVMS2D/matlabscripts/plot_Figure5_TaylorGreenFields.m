% Figure 5: Taylor-Green vortex at t = 1 on 64^2: vorticity of the exact
% solution, with the L2-projected viscous term and without it, same colours.
clc; close all; clear;
setenv('CDI_FS', '20');
S = plot_style();
here = fileparts(mfilename('fullpath'));
Re = 100; F = exp(-8*pi^2/Re); k = 2*pi;
[Xq, Yq] = meshgrid(linspace(0, 1, 257));
runs = {'', 'TGV2D_N64_ViscousTerm/TGV2D_Re100_CPU_S0P5_N64_L2Proj', 'TGV2D_N64_ViscousTerm/TGV2D_Re100_CPU_S0P5_N64_NoVisc'}; names = {'Exact', 'L^2-projected viscous term', 'No viscous term'};
fig = S.figure(1750, 560);
tl = tiledlayout(fig, 1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
wmax = 2*k*F;                                   % exact peak vorticity at t = 1
for j = 1:3
    ax = nexttile(tl); hold(ax, 'on');
    if j == 1
        UX = sin(k*Xq).*cos(k*Yq)*F; UY = -cos(k*Xq).*sin(k*Yq)*F;
    else
        d = fullfile(here, '..', 'output', 'nova', runs{j});
        U = readmatrix(fullfile(d, 'ux_timeseries.csv')); V = readmatrix(fullfile(d, 'uy_timeseries.csv'));
        x = U(:,1); y = U(:,2); u = U(:,end); v = V(:,end);
        % periodic mesh: repeat the nodes of x = 0 and y = 0 at 1 before interpolating
        ex = x < 1e-9; x = [x; x(ex) + 1]; y = [y; y(ex)]; u = [u; u(ex)]; v = [v; v(ex)];
        ey = y < 1e-9; x = [x; x(ey)]; y = [y; y(ey) + 1]; u = [u; u(ey)]; v = [v; v(ey)];
        UX = griddata(x, y, u, Xq, Yq, 'cubic'); UY = griddata(x, y, v, Xq, Yq, 'cubic');
    end
    h = Xq(1,2) - Xq(1,1);
    [~, dudy] = gradient(UX, h); [dvdx, ~] = gradient(UY, h);
    W = dvdx - dudy;
    S.field(ax, Xq, Yq, W); colormap(ax, S.cmap); clim(ax, [-wmax wmax]);
    contour(ax, Xq, Yq, W, linspace(-wmax, wmax, 11), 'LineColor', [0 0 0], 'LineWidth', 0.5);
    hs = streamslice(ax, Xq, Yq, UX, UY, 1.2); set(hs, 'Color', 'w', 'LineWidth', 0.8);
    style_field_axes(ax, S, 1, 1); xticks(ax, 0:0.5:1); yticks(ax, 0:0.5:1);
    title(ax, sprintf('%s: max |\\omega| = %.2f', names{j}, max(abs(W(:)))));
    if j == 3, add_colorbar(ax, S, 'Vorticity (\omega)'); end
end
exportgraphics(fig, fullfile(here, '..', 'output', 'nova', 'Figure5_TaylorGreenFields.png'), 'Resolution', 200, 'BackgroundColor', 'w');
