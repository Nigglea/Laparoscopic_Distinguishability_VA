clear; clc;

%% ================= CONFIG =================
signal_dirs   = ["../proof_of_concept/labels", "./tissue_interaction"];   % carpetas con los .wav
metadata_path = "./groundtruth_ieee_access.csv";
n_examples    = 2;           % primeros eventos por accion
lpf           = 100;         % pasa bajos de la envolvente (Hz)
fs            = 16667;       % frecuencia de referencia
out_dir       = "./figs_examples";

% cada figura: nombre, accion sin contacto, accion con contacto, titulos de columna
figs = {
    "fig5_grasper", "grasp-close-free", "grasp-close", {'Grasp close free', 'Grasp close'}
    "fig5_scissor", "cut-close-free",   "cut-foam",    {'Cut close free',   'Cut foam'}
};

set(groot, 'defaultTextInterpreter', 'latex');
set(groot, 'defaultAxesTickLabelInterpreter', 'latex');
set(groot, 'defaultLegendInterpreter', 'latex');

%% ================= METADATA =================
metadata = readtable(metadata_path, 'TextType', 'string');
metadata = sortrows(metadata, {'filename', 't1'});      % orden de grabacion
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

%% ================= FIGURAS =================
for fi = 1:size(figs, 1)
    name    = figs{fi, 1};
    actions = [figs{fi, 2}, figs{fi, 3}];
    titles  = figs{fi, 4};

    fig = figure('Units', 'centimeters', 'Position', [2 2 9 7], 'Color', 'w');
    tl = tiledlayout(fig, n_examples, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
    ax = gobjects(n_examples, 2);

    for col = 1:2                                        % col 1 = sin contacto, col 2 = con contacto
        ex = readtable("fig5_examples.csv", 'TextType', 'string');
        ex = ex(ex.action == actions(col), :);
        meta_a = table();
        for k = 1:height(ex)
            hit = metadata(metadata.filename == ex.filename(k) & abs(metadata.start - ex.start(k)) < 1e-6, :);
            meta_a = [meta_a; hit(1, :)];
        end

        for row = 1:n_examples
            % leer archivo
            path = "";
            for d = signal_dirs
                if isfile(fullfile(d, meta_a.filename(row)))
                    path = fullfile(d, meta_a.filename(row));
                end
            end
            assert(path ~= "", "No se encontro " + meta_a.filename(row));
            [x, fs_file] = audioread(path);
            if fs_file ~= fs
                x = resample(x, fs, fs_file);
            end
            x = x - mean(x);
            env = Homomorphic_Envelope_with_Hilbert(abs(x), fs, lpf);   % mismo procesamiento que Figs 3, 4 y 6

            % segmento refinado t1-t2
            i1 = max(1, round(meta_a.t1(row) * fs) + 1);
            i2 = min(length(x), round(meta_a.t2(row) * fs) + 1);
            seg = x(i1:i2);
            seg_env = env(i1:i2);
            t = (0:numel(seg) - 1) / fs;

            ax(row, col) = nexttile(tl, (row - 1) * 2 + col);
            plot(ax(row, col), t, seg, 'LineWidth', 0.5);
            hold(ax(row, col), 'on');
            plot(ax(row, col), t, seg_env, 'LineWidth', 1.5);
            hold(ax(row, col), 'off');
            grid(ax(row, col), 'on');
            if row == 1
                title(ax(row, col), titles{col}, 'FontWeight', 'normal');
            end
        end
    end

    % misma escala en los cuatro paneles, ticks solo en los bordes
    linkaxes(ax(:), 'xy');
    xlim(ax(1), [0, max(cellfun(@(h) max(h.Children(1).XData), num2cell(ax(:))))]);
    set(ax(1:end-1, :), 'XTickLabel', []);
    set(ax(:, 2), 'YTickLabel', []);
    xlabel(tl, 'Time (s)', 'Interpreter', 'latex');
    ylabel(tl, 'Amplitude (a.u.)', 'Interpreter', 'latex');

    exportgraphics(fig, fullfile(out_dir, name + ".pdf"), 'ContentType', 'vector');
    exportgraphics(fig, fullfile(out_dir, name + ".png"), 'Resolution', 300);
end
