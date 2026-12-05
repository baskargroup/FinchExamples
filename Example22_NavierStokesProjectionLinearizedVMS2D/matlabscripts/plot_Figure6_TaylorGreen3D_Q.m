% Figure 6: 3D Taylor-Green vortex, iso-surfaces of the Q-criterion coloured
% by the velocity magnitude, at selected snapshots of fields3d.bin.
%   CDI_OUTDIR  results folder relative to the example (default output/nova/TGV3D_Re1600/TGV3D_Re1600_GPU_S0P5_N64_DT0P049)
%   TGV_FRAMES  snapshot indices (default: 4 spread over the run), TGV_Q the iso-value
%               in units of (U/L)^2 (default 0.5), TGV_NAME the output file name.
clc; close all; clear;
here = fileparts(mfilename('fullpath'));
d = getenv('CDI_OUTDIR'); if isempty(d), d = 'output/nova/TGV3D_Re1600/TGV3D_Re1600_GPU_S0P5_N64_DT0P049'; end
d = fullfile(here, '..', d);
fid = fopen(fullfile(d, 'fields3d.bin')); hdr = fread(fid, 2, 'int32'); N = hdr(1); ns = hdr(2);
xyz = fread(fid, [N 3], 'single'); U = fread(fid, [N 3*ns], 'single'); fclose(fid);
t = readmatrix(fullfile(d, 'snapshot_times.csv')) * 2*pi;        % in L/U
n = round(N^(1/3)); [~, o] = sortrows(xyz, [3 2 1]);
frames = str2num(getenv('TGV_FRAMES')); %#ok<ST2NM>
if isempty(frames), frames = round(linspace(1, ns, 4)); end
q0 = str2double(getenv('TGV_Q')); if isnan(q0), q0 = 0.5; end
name = getenv('TGV_NAME'); if isempty(name), name = 'Figure6_TaylorGreen3D_Q.png'; end
k = 2*pi; h = 1/n;
dd = @(f, dim) (circshift(f, -1, dim) - circshift(f, 1, dim)) / (2*h);   % periodic central difference
grid3 = @(v) permute(reshape(v(o), [n n n]), [2 1 3]);                   % (y, x, z) as meshgrid
wrap = @(f) f([1:end 1], [1:end 1], [1:end 1]);                          % close the periodic box
[X, Y, Z] = meshgrid((0:n)/n);
fig = figure('Color', 'k', 'Position', [50 50 420*numel(frames) 460], 'InvertHardcopy', 'off');
tl = tiledlayout(fig, 1, numel(frames), 'TileSpacing', 'none', 'Padding', 'tight');
for j = 1:numel(frames)
    f = frames(j);
    u = grid3(U(:, 3*f-2)); v = grid3(U(:, 3*f-1)); w = grid3(U(:, 3*f));
    % meshgrid layout: dim 1 = y, dim 2 = x, dim 3 = z
    ux = dd(u, 2); uy = dd(u, 1); uz = dd(u, 3);
    vx = dd(v, 2); vy = dd(v, 1); vz = dd(v, 3);
    wx = dd(w, 2); wy = dd(w, 1); wz = dd(w, 3);
    Q = -0.5 * (ux.^2 + vy.^2 + wz.^2 + 2*uy.*vx + 2*uz.*wx + 2*vz.*wy) / k^2;
    sp = sqrt(u.^2 + v.^2 + w.^2);
    ax = nexttile(tl); hold(ax, 'on');
    p = patch(ax, isosurface(X, Y, Z, wrap(Q), q0));
    isonormals(X, Y, Z, wrap(Q), p); isocolors(X, Y, Z, wrap(sp), p);
    set(p, 'FaceColor', 'interp', 'EdgeColor', 'none', 'SpecularStrength', 0.4, 'AmbientStrength', 0.45);
    colormap(ax, parula(256)); clim(ax, [0 1]);
    plot3(ax, [0 1 1 0 0 0 1 1 0 0 1 1 1 1 0 0], [0 0 1 1 0 0 0 1 1 0 0 0 1 1 1 1], [0 0 0 0 0 1 1 1 1 1 1 0 0 1 1 0], '-', 'Color', [0.6 0.6 0.6], 'LineWidth', 0.6);
    axis(ax, 'equal', 'off'); ax.Toolbar.Visible = 'off'; xlim(ax, [0 1]); ylim(ax, [0 1]); zlim(ax, [0 1]);
    view(ax, 45, 35.264); camlight(ax, 'headlight'); camlight(ax, 'right'); lighting(ax, 'gouraud');
    title(ax, sprintf('t = %.1f', t(f)), 'Color', 'w', 'FontSize', 20, 'FontWeight', 'normal');
    fprintf('frame %d: t = %.2f, max Q = %.3f, max |u| = %.3f\n', f, t(f), max(Q(:)), max(sp(:)));
end
exportgraphics(fig, fullfile(d, name), 'Resolution', 200, 'BackgroundColor', 'k');
fprintf('written: %s\n', fullfile(d, name));
