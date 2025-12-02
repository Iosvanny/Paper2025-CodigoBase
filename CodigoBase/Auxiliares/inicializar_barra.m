function h = inicializar_barra(mensaje, total_iteraciones)
% Esta función crea una barra de progreso con estimación de tiempo

    h.fig = waitbar(0, mensaje, ...
        'Name', 'Progreso', ...
        'CreateCancelBtn','setappdata(gcbf,''canceling'',1)');
    h.start_time = tic;
    h.total = total_iteraciones;
end
