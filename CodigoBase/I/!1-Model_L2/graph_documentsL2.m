function documents = graph_documentsL2(modeloL2, l, num_docs,informacion)
    % Graficar hasta num_docs funciones evaluadas en l puntos (versión GPU compatible)

    tic;
    fprintf('Graficando %d documentos en L2 evaluados en %d puntos (GPU compatible)...\n', num_docs, l);

    dim_total = numel(modeloL2);
    num_docs = min(num_docs, dim_total);  

    % Dominio fijo [1, l] en l puntos (puede adaptarse si el dominio cambia)
    x_cpu = linspace(1, l, l);

    % Evaluación en GPU si está disponible
    use_gpu = gpuDeviceCount > 0;
    if use_gpu
        x = gpuArray(x_cpu);
        fprintf('Usando GPU para la evaluación.\n');
    else
        x = x_cpu;
        fprintf('Usando CPU para la evaluación.\n');
    end

    figure("Name",informacion,"NumberTitle","off");
    hold on;
    grid on;
    colors = lines(num_docs);
    documents = zeros(num_docs, numel(x_cpu));  % resultado final (en CPU)

    for i = 1:num_docs
        f = modeloL2{i};
        try
            y_gpu = f(x);
            y = gather(y_gpu);
        catch
            warning('No se pudo evaluar la función del documento %d. Se asignan ceros.', i);
            y = zeros(1, numel(x_cpu));
        end

        documents(i, :) = y;
        plot(x_cpu, y, 'DisplayName', ['Documento ', num2str(i)], 'Color', colors(i,:));
        drawnow limitrate;
    end

    title(sprintf('Primeros %d documentos en L2 (l = %d)', num_docs, l));
    xlabel('x'); ylabel('y');

    if num_docs <= 10
        legend(Location = "bestoutside");
        legend show;
        drawnow;
    end

    tiempo = toc;
    fprintf('Tiempo total: %.4f segundos\n', tiempo);
end

