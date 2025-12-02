function plot_metrics(precision, recall_values, f1_score, purity)
    % Crear un gráfico de barras para las métricas
    figure;
    metric_names = {'Precisión', 'Recall Promedio', 'F1-score', 'Pureza'};
    metric_values = [precision, mean(recall_values), f1_score, purity];

    % Dibujar gráfico de barras
    bar(metric_values);
    set(gca, 'XTickLabel', metric_names);
    ylabel('Valor');
    title('Métricas de Evaluación del Agrupamiento');
    ylim([0, 1]);  % Escala de 0 a 1
end

% Métricas calculadas previamente
precision_value = 0.85;
recall_values = [0.9, 0.8, 0.85];
f1_score = 0.87;
purity_value = 0.88;

% Visualizar las métricas
plot_metrics(precision_value, recall_values, f1_score, purity_value);
