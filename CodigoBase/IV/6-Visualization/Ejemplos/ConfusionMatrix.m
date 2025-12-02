function ConfusionMatrix(true_labels, cluster_labels)
    % Crear la matriz de confusión
    unique_classes = unique(true_labels);
    conf_matrix = confusionmat(true_labels, cluster_labels,'Order', unique_classes);
    
    % Visualizar la matriz de confusión
    figure;
    heatmap(conf_matrix, 'Title', 'Matriz de Confusión', ...
            'XLabel', 'Clústeres', 'YLabel', 'Clases Reales', ...
            'ColorbarVisible', 'on');

    % Etiquetas de los ejes
    xlabel('Clústeres');
    ylabel('Clases Reales');
end

% % Etiquetas reales y de clúster de ejemplo
% true_labels = [1; 1; 0; 0; 2; 2; 2; 2; 2];
% cluster_labels = [1; 1; 2; 2; 3; 3; 3; 2; 2];
% 
% % Mostrar la matriz de confusión
% ConfusionMatrix(true_labels, cluster_labels);
