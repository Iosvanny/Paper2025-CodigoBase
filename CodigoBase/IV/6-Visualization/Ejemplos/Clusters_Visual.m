function visualize_clusters(data, cluster_labels)
    
    % Verificar que el número de etiquetas coincida con el número de filas
    [m, n] = size(data);
    if length(cluster_labels) ~= m
        error('El número de etiquetas de clúster debe coincidir con el número de filas en los datos.');
    end

    % Crear la figura
    figure;

    % Visualización en 2D o 3D
    if n == 2
        gscatter(data(:, 1), data(:, 2), cluster_labels, 'rgbcmyk', 'o', 8);
        xlabel('Característica 1');
        ylabel('Característica 2');
    elseif n == 3
        scatter3(data(:, 1), data(:, 2), data(:, 3), 50, cluster_labels, 'filled');
        xlabel('Característica 1');
        ylabel('Característica 2');
        zlabel('Característica 3');
    else
        error('La visualización solo admite datos de 2 o 3 dimensiones.');
    end

    title('Visualización de Clústeres');
    grid on;
end

% Datos de ejemplo en 2D (20 puntos)
data = [randn(10, 2) + 2; randn(10, 2) - 2];

% Etiquetas de clúster (20 etiquetas, coincidiendo con los puntos)
cluster_labels = [1; 1; 1; 1; 1; 2; 2; 2; 2; 2; 3; 3; 3; 3; 3; 4; 4; 4; 4; 4];

% Visualizar los clústeres
visualize_clusters(data, cluster_labels);
