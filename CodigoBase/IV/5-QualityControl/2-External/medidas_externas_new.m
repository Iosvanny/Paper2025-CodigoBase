function [accuracy_value, precision_per_class, average_precision, ...
    recall_per_class, average_recall, f1_score, ...
    entropy_value, YPredicted, weighted_precision, weighted_recall,weighted_f1_score] = ...
    medidas_externas_new(true_labels, YPredicted, matriz_de_confusion, informacion)
    %Esta función calcula las medidas externas de los métodos, aplica el algoritmo de Munkres en caso "no supervisado"
    
    %INPUT
    %.true_labels = Etiquetas reales
    %.YPredicted = Etiquetas predichas en la Etapa 3
    %.matriz_de_confusion = 'si' o 'no' (si quiere que se muestre la matriz de confusion) 
    %.supervisado ='si' o 'no' (si el metodo de clasificacion fue supervisado [SVM, KNN] o no [NMF])

    % Asegurar vectores columna
    true_labels = true_labels(:);
    YPredicted = YPredicted(:);

    size(true_labels);
    size(YPredicted);

    unique_classes = unique(true_labels);

    % Preliminares
    q = numel(unique(true_labels));
    k = numel(unique(YPredicted));
    N = numel(true_labels);

    % Accuracy 
    %[accuracy_value, YPredicted] = accuracy_func(true_labels, YPredicted, supervisado);

    accuracy_value=sum(string(true_labels) == string(YPredicted)) / numel(true_labels) * 100;

    % unique_classes
    % unique(YPredicted)

    % Matriz de confusión alineada
    confMat = confusionmat(true_labels, YPredicted, 'Order', unique_classes);

    % Soporte por clase 
    support_per_class = sum(confMat, 2);  % número de verdaderos por clase
    classif_per_class = sum(confMat,1); % número de clasificaciones por clase

    % Precisión por clase
    precision_per_class = zeros(1, q);
    for i = 1:q
        col_sum = sum(confMat(:, i));
        if col_sum > 0
            precision_per_class(i) = confMat(i, i) / col_sum * 100;
        else
            precision_per_class(i) = 0;
        end
    end
    average_precision = mean(precision_per_class);
    weighted_precision = sum(support_per_class .* precision_per_class') / N;

    % Recall por clase
    recall_per_class = zeros(1, q);
    for i = 1:q
        row_sum = sum(confMat(i, :));
        if row_sum > 0
            recall_per_class(i) = confMat(i, i) / row_sum * 100;
        else
            recall_per_class(i) = 0;
        end
    end
    average_recall = mean(recall_per_class);
    weighted_recall = sum(support_per_class .* recall_per_class') / N;

    % F1-score global basado en promedios 
    if average_precision + average_recall > 0
        f1_score = 2 * (average_precision * average_recall) / (average_precision + average_recall);
        weighted_f1_score=2 * (weighted_precision * weighted_recall) / (weighted_precision + weighted_recall);
    else
        f1_score = 0;
        weighted_f1_score=0;
    end

    % Entropía
    all_labels = union(unique(true_labels), unique(YPredicted));
    % Intersecciones = confusionmat(true_labels, YPredicted, 'Order', unique(true_labels))
    [q, k] = size(confMat);
    
    ElemClust = sum(confMat, 1);  % n_j
    Entvec = zeros(1, k);
    sumando_entropyc = zeros(1, q);

    for j = 1:k
        for i = 1:q
            if confMat(i,j) > 0 && ElemClust(j) > 0
                pij = confMat(i,j) / ElemClust(j);
                sumando_entropyc(i) = pij * log(pij);
            else
                sumando_entropyc(i) = 0;
            end
        end
        Entvec(j) = -1 / log(q) * sum(sumando_entropyc);
    end

    sumando_entropy = ElemClust / N .* Entvec;
    entropy_value = sum(sumando_entropy);
    
    %ARI, NMI, homogeneidad, completitud, y V_measure 
    %[ARI, NMI, homogeneidad, completitud,V_measure] = medidas_externas_arinmi(true_labels, YPredicted);
    
    % Matriz de confusión opcional 
    if matriz_de_confusion == 'si'
        nombre_matrizconf=string("ME_ConfMat: ")+string(informacion);
        figure('Name',nombre_matrizconf,'NumberTitle','on');
        cm=confusionchart(string(true_labels), string(YPredicted));
        cm.RowSummary = 'row-normalized';
        cm.ColumnSummary = 'column-normalized';
        drawnow;
    end

    % Tabla resumen por clase 
    fprintf('--- Métricas externas por clase ---\n\n');
    metrics_table = table(unique_classes, support_per_class,classif_per_class',diag(confMat), precision_per_class', recall_per_class', ...
        'VariableNames', {'Clase','Soporte','Clasificados por clase','Correctas', 'Precision (%)', 'Recall (%)'});
    total_soporte = sum(metrics_table.Soporte);
    total_correctas = sum(metrics_table.Correctas);

    disp(metrics_table);

    fprintf('\n--- Resumen ---\n');
    fprintf('Total Correctas:                            %d\n', total_correctas);
    fprintf('Total Clasificaciones:                      %d\n', total_soporte);
    % --- Resumen global ---
    fprintf('\n--- Métricas externas del agrupamiento ---\n\n');
    fprintf('*Accuracy:                                  %.2f%%\n', accuracy_value);
    fprintf('*Entropía:                                  %.4f bits\n', entropy_value);
    %fprintf('\n--- Métricas externas globales (ponderadas) ---\n\n');
    fprintf('*Precisión ponderada:                       %.2f%%\n', weighted_precision);
    fprintf('*Recall ponderado:                          %.2f%%\n', weighted_recall);
    fprintf('*F1-score ponderado:                        %.2f%%\n', weighted_f1_score);
    % fprintf('*Adjusted Rand Index (ARI):                 %.2f%%\n', ARI);
    % fprintf('*Normalized Mutual Information (NMI):       %.2f%%\n', NMI);
    % fprintf('*Homogeneidad:                              %.2f%%\n', homogeneidad);
    % fprintf('*Completitud:                               %.2f%%\n', completitud);
    % fprintf('*V-measure:                                 %.2f%%\n', V_measure);
    fprintf('-----------------------------------\n');
    %fprintf('\n--- Métricas externas globales (macro) ---\n\n');
    fprintf(' Precisión promedio:                        %.2f%%\n', average_precision);
    fprintf(' Recall promedio:                           %.2f%%\n', average_recall);
    fprintf(' F1-score (macro):                          %.2f%%\n', f1_score);
end