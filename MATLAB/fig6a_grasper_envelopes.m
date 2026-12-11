close all, clear all

% misma fuente que el resto de las figuras (Computer Modern)
set(groot, 'defaultTextInterpreter', 'latex');
set(groot, 'defaultAxesTickLabelInterpreter', 'latex');
set(groot, 'defaultColorbarTickLabelInterpreter', 'latex');

% ================= CONFIG =================
csv_path = '../../../groundtruth_ieee_access.csv';
signal_dirs = {'../../../../proof_of_concept/labels', '../../../tissue_interaction'};  % agrega las carpetas que falten
lpf = 100;                                        % Hz, igual que en el paper
half_win_s = 0.75;                                % ventana de +-half_win_s alrededor de t3
sr_ref = 16667;                                   % para fijar el mismo numero de muestras en todos los eventos
n_half = round(half_win_s * sr_ref);
acciones = {'grasp-close-free', 'grasp-close'};              % libre, contacto
titulo = '(a) Grasper';
etiquetas_y = {'Grasp close free', 'Grasp close'};    % alias de la Tabla 1
out_name = 'fig6_grasper';

T = readtable(csv_path, 'TextType', 'string');

% ================= ENVOLVENTES =================
E = cell(1, 2);  R = cell(1, 2);   % envolventes y |senal|
for c = 1:2
    d = T(T.action == acciones{c}, :);
    d = sortrows(d, {'filename', 't1'});          % orden de grabacion
    M = nan(height(d), 2*n_half + 1);  A = M;
    for k = 1:height(d)
        f = '';
        for s = 1:numel(signal_dirs)
            if isfile(fullfile(signal_dirs{s}, d.filename(k)))
                f = fullfile(signal_dirs{s}, d.filename(k)); break
            end
        end
        if isempty(f), error('No encontrado: %s', d.filename(k)); end
        [x, fs] = audioread(f);
        % ventana fija centrada en t3 (punto medio del segmento refinado)
        center = round(d.t3(k)*fs) + 1;
        idx = center-n_half : center+n_half;
        ok = idx >= 1 & idx <= numel(x);          % si toca el borde del archivo, queda en NaN
        seg = x(idx(ok));
        env_k = Homomorphic_Envelope_with_Hilbert(seg, fs, lpf);
        M(k, ok) = env_k;
        A(k, ok) = abs(seg);
    end
    fprintf('%s: %d eventos\n', acciones{c}, height(d));
    E{c} = M;  R{c} = A;
end

% ================= FIGURAS =================
% como en el codigo original: 100 eventos libres y justo debajo los 100 con contacto
t = (-n_half:n_half) / sr_ref;
n_free = size(E{1}, 1);
datos = {[R{1}; R{2}], [E{1}; E{2}]};
nombres = {[out_name '_abs'], [out_name '_env']};
etiquetas = {'$|$Signal$|$ (a.u.)', 'Envelope amplitude (a.u.)'};

for f = 1:2
    Z = datos{f};
    figure('Units', 'centimeters', 'Position', [2 2 9 8], 'Color', 'w');
    h = imagesc(t, 1:size(Z, 1), Z);             % una sola escala para ambas condiciones
    set(h, 'AlphaData', ~isnan(Z));
    colormap(jet)
    hold on, yline(n_free + 0.5, 'w-', 'LineWidth', 1.5)        % separacion libre / contacto
    set(gca, 'YTick', [n_free/2, n_free + (size(Z,1)-n_free)/2], ...
             'YTickLabel', etiquetas_y, ...
             'YTickLabelRotation', 90, 'TickLength', [0 0])   % etiquetas verticales, sin marcas
    xlabel('Time relative to event center (s)')
    cb = colorbar; cb.Label.String = etiquetas{f}; cb.Label.Interpreter = 'latex';
    title(titulo)
    exportgraphics(gcf, [nombres{f} '.png'], 'Resolution', 600)
    exportgraphics(gcf, [nombres{f} '.pdf'], 'ContentType', 'vector')
end
