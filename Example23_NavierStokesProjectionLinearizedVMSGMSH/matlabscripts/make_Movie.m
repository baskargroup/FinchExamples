% Movie of the velocity magnitude and vorticity of a run (all snapshots).
% view_box = [xmin xmax ymin ymax] (default: the whole domain).
% Usage (from this folder):  matlab -batch "run_name = 'Cylinder_Re100_CPU_S0P5_HC0P004'; make_Movie"
% Reads ../output/<run_name>/{ux,uy}_timeseries.csv and elements.csv; writes Movie.mp4 there.
if ~exist('run_name', 'var'), run_name = 'cylinder'; end
here = fileparts(mfilename('fullpath'));
out  = fullfile(here, '..', 'output', run_name);
ux = readmatrix(fullfile(out, 'ux_timeseries.csv'));
uy = readmatrix(fullfile(out, 'uy_timeseries.csv'));
tri = readmatrix(fullfile(out, 'elements.csv'));
tt = readmatrix(fullfile(out, 'snapshot_times.csv'));
x = ux(:, 1); y = ux(:, 2); U = ux(:, 3:end); V = uy(:, 3:end); n = numel(x);
% vorticity dv/dx - du/dy: constant on each linear triangle, averaged to the nodes by area
x1 = x(tri(:,1)); x2 = x(tri(:,2)); x3 = x(tri(:,3));
y1 = y(tri(:,1)); y2 = y(tri(:,2)); y3 = y(tri(:,3));
A2 = (x2 - x1).*(y3 - y1) - (x3 - x1).*(y2 - y1);
bx = [y2 - y3, y3 - y1, y1 - y2] ./ A2;  by = [x3 - x2, x1 - x3, x2 - x1] ./ A2;
area = abs(A2) / 2;  an = accumarray(tri(:), repmat(area, 3, 1), [n 1]);
vort = @(u, v) accumarray(tri(:), repmat((sum(bx .* v(tri), 2) - sum(by .* u(tri), 2)) .* area, 3, 1), [n 1]) ./ an;
if ~exist('view_box', 'var'), view_box = [min(x) max(x) min(y) max(y)]; end
smax = prctile(reshape(sqrt(U.^2 + V.^2), [], 1), 99.9);
wl = 0.25 * max(abs(vort(U(:, end), V(:, end))));

fig = figure('Visible', 'off', 'Color', 'w', 'Position', [100 100 1500 700]);
names = {'velocity magnitude', 'vorticity'};
for m = 1:2
    ax(m) = subplot(2, 1, m);
    ph(m) = patch('Faces', tri, 'Vertices', [x y], 'FaceVertexCData', zeros(n, 1), 'FaceColor', 'interp', 'EdgeColor', 'none');
    colormap(ax(m), jet(256)); cb = colorbar; cb.FontSize = 14;
    axis equal; axis(view_box); set(ax(m), 'FontSize', 14, 'Layer', 'top', 'Box', 'on'); ylabel('y');
    th(m) = title('', 'FontWeight', 'normal', 'FontSize', 16);
end
clim(ax(1), [0 smax]); clim(ax(2), [-wl wl]); xlabel(ax(2), 'x');
% frames as PNG files, then ffmpeg (getframe with VideoWriter gave sheared frames on this display)
fr = fullfile(tempdir, ['frames_' run_name]); if exist(fr, 'dir'), rmdir(fr, 's'); end; mkdir(fr);
for k = 1:numel(tt)
    ph(1).FaceVertexCData = sqrt(U(:, k).^2 + V(:, k).^2);
    ph(2).FaceVertexCData = vort(U(:, k), V(:, k));
    for m = 1:2, th(m).String = sprintf('%s, t = %.2f', names{m}, tt(k)); end
    exportgraphics(fig, fullfile(fr, sprintf('f%04d.png', k)), 'Resolution', 120);
end
close(fig);
ffmpeg = '/opt/homebrew/bin/ffmpeg';
cmd = sprintf('%s -loglevel error -y -framerate 20 -i "%s" -vf "scale=trunc(iw/2)*2:trunc(ih/2)*2" -c:v libx264 -pix_fmt yuv420p -crf 18 "%s"', ...
              ffmpeg, fullfile(fr, 'f%04d.png'), fullfile(out, 'Movie.mp4'));
status = system(cmd); if status ~= 0, error('ffmpeg failed'); end
rmdir(fr, 's');
fprintf('written: Movie.mp4 (%d frames) in %s\n', numel(tt), out);
