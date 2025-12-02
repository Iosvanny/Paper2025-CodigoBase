function actualizar_barra(h, actual)
% ACTUALIZAR_BARRA - Actualiza barra de progreso con estimación de tiempo restante
%
% Uso:
%   actualizar_barra(h, iteracion_actual);

    elapsed = toc(h.start_time);
    progreso = actual / h.total;
    tiempo_restante = elapsed / progreso - elapsed;

    mins = floor(tiempo_restante / 60);
    secs = mod(round(tiempo_restante), 60);

    mensaje = sprintf('%.1f%% completado - Tiempo restante: %02d:%02d min', ...
                      progreso*100, mins, secs);
    waitbar(progreso, h.fig, mensaje);

    % Cancelación por el usuario
    if getappdata(h.fig, 'canceling')
        delete(h.fig);
        error('Proceso cancelado por el usuario.');
    end

    % Cerrar automáticamente al final
    if actual == h.total
        pause(0.2);
        delete(h.fig);
    end
end
