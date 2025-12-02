function guardar_resultados(fig_names, var_struct, folder_name)
% GUARDAR_RESULTADOS (formato expandido)
% Guarda variables en .mat, exporta figuras .png en alta resolución y cierra el diary.
% - Aumenta tamaño del lienzo (pixels)
% - Márgenes holgados en ejes (LooseInset)
% - Ajustes para tiledlayout (Padding/TileSpacing)
% - Exporta a 300 DPI con fondo blanco
%
% INPUTS:
%   fig_names   : cellstr con nombres de figuras "principales" (van a carpeta raíz)
%   var_struct  : struct con variables a guardar
%   folder_name : carpeta de salida (debe existir)

    if ~exist(folder_name, 'dir')
        error('La carpeta %s no existe.', folder_name);
    end

    % ===== LIMPIAR imágenes anteriores en carpeta principal =====
    delete(fullfile(folder_name, '*.png'));

    % ===== Crear o limpiar subcarpeta para figuras adicionales =====
    subfolder_name = fullfile(folder_name, 'Figuras_secundarias');
    if ~exist(subfolder_name, 'dir')
        mkdir(subfolder_name);
    else
        delete(fullfile(subfolder_name, '*.png'));  % Eliminar imágenes previas
    end

    % ===== Guardar variables en .mat =====
    [~, carpeta_base] = fileparts(folder_name);
    matfile_path = fullfile(folder_name, [carpeta_base, '.mat']);
    save(matfile_path, '-struct', 'var_struct');

    % ===== Diagnóstico de figuras ocultas en memoria =====
    figs_all = findall(groot, 'Type', 'figure');
    figs_ocultas = figs_all(strcmp({figs_all.Visible}, 'off'));
    if ~isempty(figs_ocultas)
        fprintf('Se detectaron %d figura(s) OCULTA(S) en memoria:\n', numel(figs_ocultas));
        for i = 1:numel(figs_ocultas)
            fprintf('   • Figura #%d - Name: "%s"\n', figs_ocultas(i).Number, figs_ocultas(i).Name);
        end
    end

    % ===== Parámetros de exportación "expandida" =====
    % Tamaño grande en píxeles (16:9 por defecto). Si hay pantalla disponible, se adapta.
    try
        scr = get(groot, 'Screensize');
        targetW = min(1920, max(1400, scr(3) - 160));   % ancho 1400–1920 px
    catch
        targetW = 1800;                                  % fallback headless
    end
    targetH = round(targetW * 9 / 16);                   % relación 16:9
    DPI      = 300;                                      % resolución de salida

    % ===== Guardar figuras visibles =====
    figs = findobj('Type', 'figure', '-depth', 1);  % solo figuras visibles
    for i = 1:length(figs)
        fig = figs(i);

        if isempty(fig.Name)
            continue;  % omitir sin nombre
        end

        nombre_archivo = matlab.lang.makeValidName(fig.Name);

        % ---------- Formato expandido del lienzo ----------
        % Unidades en píxeles y posición/tamaño grande
        try
            fig.Units = 'pixels';
            % Posicionar sin salirse del borde
            fig.Position = [50, 50, targetW, targetH];
        catch
            % En caso de restricción (por ejemplo, -nodisplay), intentar normalized
            fig.Units = 'normalized';
            fig.OuterPosition = [0 0 1 1];
        end

        % Ajuste para exportación consistente
        fig.PaperUnits       = 'inches';
        fig.PaperPositionMode = 'auto';
        fig.InvertHardcopy   = 'off'; % respeta fondo

        % ---------- Desahogar márgenes de los ejes ----------
        % Para cada axes, usar márgenes "holgados" según su TightInset
        axs = findall(fig, 'Type', 'axes');
        for k = 1:numel(axs)
            ax = axs(k);
            if ~isempty(ax) && isvalid(ax)
                ti = get(ax, 'TightInset');              % [left bottom right top]
                if isempty(ti), ti = [0.02 0.02 0.02 0.02]; end
                pad = 0.02;                               % acolchado mínimo (norm.)
                li  = max(ti, [pad pad pad pad]);        % margen holgado
                try
                    % LooseInset controla espacio externo del axes
                    set(ax, 'LooseInset', li);
                catch
                    % algunos ejes no admiten LooseInset (colorbar, etc.)
                end
                % Evitar recortes de títulos/etiquetas extensos
                ax.Layer = 'top';
                box(ax, 'on');
            end
        end

        % ---------- Ajustes para tiledlayout (si aplica) ----------
        tls = findall(fig, 'Type', 'tiledlayout');
        for k = 1:numel(tls)
            try
                tls(k).Padding     = 'loose';
                tls(k).TileSpacing = 'loose';
            catch
            end
        end

        drawnow;

        % ---------- Rutas de guardado ----------
        if any(strcmp(fig.Name, fig_names))
            ruta = fullfile(folder_name, [nombre_archivo, '.png']);
        else
            ruta = fullfile(subfolder_name, [nombre_archivo, '.png']);
        end

        % ---------- Exportación en alta resolución y fondo blanco ----------
        try
            exportgraphics(fig, ruta, ...
                'Resolution', DPI, ...
                'BackgroundColor', 'white');
        catch
            % Fallback a print si exportgraphics falla en algún entorno
            try
                print(fig, '-dpng', sprintf('-r%d', DPI), ruta);
            catch ME
                warning('No se pudo exportar la figura "%s": %s', fig.Name, ME.message);
            end
        end

        % Cerrar después de guardar (mantén si prefieres revisar visualmente)
        close(fig);
    end

    % ===== Cerrar el diary si está abierto =====
    try
        diary off;
    catch
        % En caso de que no esté activo, no hacer nada
    end

    fprintf('Todos los resultados se guardaron correctamente en: %s\n', folder_name);
end

