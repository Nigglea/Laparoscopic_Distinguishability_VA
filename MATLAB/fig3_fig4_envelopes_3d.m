clear; clc;

%% ================= CONFIG =================
signal_dirs   = ["../proof_of_concept/labels", "./tissue_interaction"];   % carpetas con los .wav
metadata_path = "./groundtruth_ieee_access.csv";
n_events      = 10;          % primeros eventos por accion
max_dur       = 1.5;         % largo de cada bloque (s)
lpf           = 100;         % pasa bajos de la envolvente (Hz)
bar_s         = 0.5;         % largo de la barra de escala (s)
out_dir       = "./figs_qualitative";

% cada figura: nombre, acciones (en orden de bloque), normalizar si/no
figs = {
    "fig3_motion_actuation", ["in","out","approach","retract","grasp-open-free","grasp-close-free","cut-open-free","cut-close-free"], false
    "fig3_gestures",         ["palp","grasp-open","grasp-close","coag","cut-foam","cut-teflon","cut-string"],                            true
    "fig4_grasper",          ["grasp-open-free","grasp-close-free","grasp-open","grasp-close"],                                          false
    "fig4_scissor",          ["cut-close-free","cut-foam","cut-teflon","cut-string"],                                                    false
};

%% ================= METADATA =================
metadata = readtable(metadata_path, 'TextType', 'string');
metadata = sortrows(metadata, {'filename', 't1'});      % orden de grabacion
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

fs = 16667;                                             % frecuencia de referencia
target_len = round(max_dur * fs);

%% ================= FIGURAS =================
for fi = 1:size(figs, 1)
    name      = figs{fi, 1};
    actions   = figs{fi, 2};
    normalize = figs{fi, 3};
    n_act     = numel(actions);

    data = zeros(n_events, target_len * n_act);

    for ai = 1:n_act
        meta_a = metadata(metadata.action == actions(ai), :);
        assert(height(meta_a) >= n_events, "Faltan eventos para " + actions(ai));
        meta_a = meta_a(1:n_events, :);                 % primeros eventos de la accion

        current = "";
        for si = 1:n_events
            % leer archivo solo si cambia
            if meta_a.filename(si) ~= current
                path = "";
                for d = signal_dirs
                    if isfile(fullfile(d, meta_a.filename(si)))
                        path = fullfile(d, meta_a.filename(si));
                    end
                end
                assert(path ~= "", "No se encontro " + meta_a.filename(si));
                [signal_raw, fs_file] = audioread(path);
                if fs_file ~= fs
                    signal_raw = resample(signal_raw, fs, fs_file);
                end
                env = Homomorphic_Envelope_with_Hilbert(abs(signal_raw - mean(signal_raw)), fs, lpf);
                current = meta_a.filename(si);
            end

            % segmento refinado t1-t2
            i1 = max(1, round(meta_a.t1(si) * fs) + 1);
            i2 = min(length(env), round(meta_a.t2(si) * fs) + 1);
            seg = env(i1:i2);

            % centrar en el bloque: ceros a los lados o recorte simetrico
            L = length(seg);
            if L < target_len
                pre = floor((target_len - L) / 2);
                seg = [zeros(pre, 1); seg; zeros(target_len - L - pre, 1)];
            elseif L > target_len
                cut = floor((L - target_len) / 2);
                seg = seg(cut + 1 : cut + target_len);
            end

            if normalize
                seg = seg / (max(seg) + eps);
            end
            data(si, (ai-1)*target_len + 1 : ai*target_len) = seg(:).';
        end
    end

    %% ----- dibujo con la funcion de Alfredo -----
    m = size(data, 2);
    figure('Units', 'centimeters', 'Position', [2 2 18.2 9]);
    despliegue3d(data', 1:m, 1:n_events);
    ax = gca; hold(ax, 'on');

    % barra de escala: en despliegue3d el tiempo (muestras) va en el eje Y
    % y los eventos en el eje X, asi que la barra va a lo largo de Y
    xl = xlim(ax); yl = ylim(ax); zl = zlim(ax);
    bar_lw = 1.0;                                 % grosor de la barra
    x0 = xl(1);                                   % junto al primer evento
    y0 = yl(1) + 0.02 * diff(yl);
    plot3(ax, [x0 x0], [y0 y0 + bar_s*fs], [zl(1) zl(1)], 'k', 'LineWidth', bar_lw);
    text(ax, x0, y0 + bar_s*fs/2, zl(1), sprintf('%.1f s', bar_s), ...
         'HorizontalAlignment', 'center', 'VerticalAlignment', 'top', 'FontSize', 8);
    xlim(ax, xl); ylim(ax, yl); zlim(ax, zl);    % no cambiar los limites de la funcion
    if normalize
        zlabel(ax, {'Normalized','amplitude'});
    else
        zlabel(ax, {'Envelope ',' amplitude (a.u.)'});
    end
    hold(ax, 'off');

    exportgraphics(gcf, fullfile(out_dir, name + ".pdf"), 'ContentType', 'vector');
    exportgraphics(gcf, fullfile(out_dir, name + ".png"), 'Resolution', 300);
    save(fullfile(out_dir, name + ".mat"), 'data', 'fs', 'actions');
end
