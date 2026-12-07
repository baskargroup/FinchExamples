% Contour plots of the final velocity magnitude, pressure and vorticity of a run.
% Usage (from this folder):  matlab -batch "run_name = 'Cylinder_Re20_CPU_S0P5_HC0P004'; plot_Fields"
%   airfoil:  matlab -batch "run_name = '...'; near_box = [-0.5 3 -1 0.8]; plot_Fields"
% near_box = [xmin xmax ymin ymax] of the second figure (default: the cylinder case).
% Reads ../output/<run_name>/{ux,uy,p}_timeseries.csv (x, y, then one column per snapshot)
% and elements.csv (three node numbers per triangle); writes Fields.png, FieldsNear.png, MeshFull.png and MeshNear.png there.
if ~exist('run_name', 'var'), run_name = 'cylinder'; end
if ~exist('snap', 'var'), snap = 0; end          % snapshot number, 0: the last one
if ~exist('near_box', 'var'), near_box = [-2 8 -2.5 2.5]; end
here = fileparts(mfilename('fullpath'));
out  = fullfile(here, '..', 'output', run_name);
ux = readmatrix(fullfile(out, 'ux_timeseries.csv'));
uy = readmatrix(fullfile(out, 'uy_timeseries.csv'));
pp = readmatrix(fullfile(out, 'p_timeseries.csv'));
tri = readmatrix(fullfile(out, 'elements.csv'));
tt = readmatrix(fullfile(out, 'snapshot_times.csv'));
x = ux(:, 1); y = ux(:, 2);
k = snap; if k == 0, k = numel(tt); end
u = ux(:, 2 + k); v = uy(:, 2 + k); p = pp(:, 2 + k);

% vorticity dv/dx - du/dy: constant on each linear triangle, averaged to the nodes by area
x1 = x(tri(:,1)); x2 = x(tri(:,2)); x3 = x(tri(:,3));
y1 = y(tri(:,1)); y2 = y(tri(:,2)); y3 = y(tri(:,3));
A2 = (x2 - x1).*(y3 - y1) - (x3 - x1).*(y2 - y1);                 % twice the area
bx = [y2 - y3, y3 - y1, y1 - y2] ./ A2;  by = [x3 - x2, x1 - x3, x2 - x1] ./ A2;
we = sum(bx .* v(tri), 2) - sum(by .* u(tri), 2);
area = abs(A2) / 2;
wn = accumarray(tri(:), repmat(we .* area, 3, 1), [numel(x) 1]) ./ accumarray(tri(:), repmat(area, 3, 1), [numel(x) 1]);

F = {sqrt(u.^2 + v.^2), p, wn};
names = {'velocity magnitude', 'pressure', 'vorticity'};
wl = 0.6 * max(abs(we));                                          % vorticity range: saturate at the body surface
full_box = [min(x) max(x) min(y) max(y)];
for view_k = 1:2
    fig = figure('Visible', 'off', 'Color', 'w', 'Position', [100 100 1500 1000]);
    for m = 1:3
        ax = subplot(3, 1, m);
        patch('Faces', tri, 'Vertices', [x y], 'FaceVertexCData', F{m}, 'FaceColor', 'interp', 'EdgeColor', 'none');
        colormap(ax, jet(256)); cb = colorbar; cb.FontSize = 14;
        if m == 3, clim([-wl wl]); end
        axis equal;
        if view_k == 1, axis(full_box); else, axis(near_box); end
        set(ax, 'FontSize', 14, 'Layer', 'top', 'Box', 'on');
        title(sprintf('%s, t = %.3g', names{m}, tt(k)), 'FontWeight', 'normal', 'FontSize', 16);
        if m == 3, xlabel('x'); end
        ylabel('y');
    end
    files = {'Fields.png', 'FieldsNear.png'};
    exportgraphics(fig, fullfile(out, files{view_k}), 'Resolution', 200);
    close(fig);
end

% mesh: the whole domain and the near box
boxes = {full_box, near_box}; files = {'MeshFull.png', 'MeshNear.png'};
for view_k = 1:2
    fig = figure('Visible', 'off', 'Color', 'w', 'Position', [100 100 1500 700]);
    triplot(tri, x, y, 'Color', [0 0.447 0.698], 'LineWidth', 0.3); axis equal; axis(boxes{view_k});
    set(gca, 'FontSize', 14, 'Box', 'on'); xlabel('x'); ylabel('y');
    title(sprintf('%d nodes, %d triangles', numel(x), size(tri, 1)), 'FontWeight', 'normal', 'FontSize', 16);
    exportgraphics(fig, fullfile(out, files{view_k}), 'Resolution', 200); close(fig);
end
fprintf('written: Fields.png, FieldsNear.png, MeshFull.png, MeshNear.png in %s\n', out);
