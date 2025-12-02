function [precision_per_class, average_precision, recall_values, average_recall, f1_score, ...
          purity_value, entropy_value, accuracy_value] = medidas_externas_bestmap(true_labels, cluster_labels, usarBestMap)
    

    % Parámetro opcional 
    if nargin < 3
        usarBestMap = true;
    end

    % Asegurar vectores columna
    true_labels = true_labels(:);
    cluster_labels = cluster_labels(:);

    % Convertir a categóricos si es necesario
    if iscell(true_labels)
        true_labels = categorical(true_labels);
    elseif isstring(true_labels)
        true_labels = categorical(cellstr(true_labels));
    elseif ~iscategorical(true_labels)
        true_labels = categorical(true_labels);
    end

    if iscell(cluster_labels)
        cluster_labels = categorical(cluster_labels);
    elseif isstring(cluster_labels)
        cluster_labels = categorical(cellstr(cluster_labels));
    elseif ~iscategorical(cluster_labels)
        cluster_labels = categorical(cluster_labels);
    end

    % Asignación óptima de etiquetas si es necesario
    if usarBestMap
        cluster_labels = bestMap(true_labels, cluster_labels);
    end

    % Clases y clusters únicos
    unique_classes = categories(true_labels);
    num_classes = length(unique_classes);

    % Matriz de confusión 
    [~, ~, true_idx] = unique(true_labels);
    [~, ~, cluster_idx] = unique(cluster_labels);
    confMat = confusionmat(true_idx, cluster_idx);

    % Accuracy 
    accuracy_value = sum(diag(confMat)) / sum(confMat(:)) * 100;

    % Recall por clase 
    recall_values = zeros(num_classes, 1);
    for i = 1:num_classes
        total_class = sum(confMat(i, :));
        if total_class == 0
            recall_values(i) = 0;
        else
            recall_values(i) = confMat(i, i) / total_class * 100;
        end
    end
    average_recall = mean(recall_values, 'omitnan');

    % Precisión por clase 
    precision_per_class = zeros(num_classes, 1);
    for i = 1:num_classes
        total_pred = sum(confMat(:, i));
        if total_pred == 0
            precision_per_class(i) = 0;
        else
            precision_per_class(i) = confMat(i, i) / total_pred * 100;
        end
    end
    average_precision = mean(precision_per_class, 'omitnan');

    % F1-score global 
    if average_precision + average_recall > 0
        f1_score = 2 * (average_precision * average_recall) / (average_precision + average_recall);
    else
        f1_score = 0;
    end

    % Entropía 
    entropy_value = Entropy(true_labels, cluster_labels);

    % Pureza formal por clase 
    N = numel(true_labels);
    purity_sum = 0;
    classes = categories(true_labels);
    clusters = categories(cluster_labels);

    for i = 1:num_classes
        class_mask = (true_labels == classes{i});
        ni = sum(class_mask);
        max_precision = 0;

        for j = 1:length(clusters)
            cluster_mask = (cluster_labels == clusters{j});
            intersec = sum(class_mask & cluster_mask);
            total_cluster = sum(cluster_mask);

            if total_cluster > 0
                precision_ij = intersec / total_cluster;
                if precision_ij > max_precision
                    max_precision = precision_ij;
                end
            end
        end

        purity_sum = purity_sum + (ni / N) * max_precision;
    end

    purity_value = purity_sum * 100;

    % Tabla resumen por clase 
    fprintf('--- Métricas externas por clase ---\n\n');
    metrics_table = table(unique_classes, precision_per_class, recall_values, ...
        'VariableNames', {'Clase', 'Precision (%)', 'Recall (%)'});
    disp(metrics_table);

    % Resumen global 
    fprintf('\n--- Métricas externas globales ---\n\n');
    fprintf('Accuracy:           %.2f%%\n', accuracy_value);
    fprintf('Precisión promedio: %.2f%%\n', average_precision);
    fprintf('Recall promedio:    %.2f%%\n', average_recall);
    fprintf('F1-score:           %.2f%%\n', f1_score);
    fprintf('Pureza (Purity):    %.2f%%\n', purity_value);
    fprintf('Entropía:           %.4f bits\n', entropy_value);
end
