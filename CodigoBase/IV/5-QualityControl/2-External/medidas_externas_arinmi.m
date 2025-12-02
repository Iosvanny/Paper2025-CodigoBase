function [ARI, NMI, homogeneity, completeness, V_measure] = medidas_externas_arinmi(true_labels, cluster_labels)
%Esta función calcula las medidas externas Adjusted Rand Index (ARI), Normalized Mutual Information (NMI) y V-medida (homogeneidad y completitud)
    
    %INPUT
    %.true_labels = Etiquetas reales
    %.YPredicted = Etiquetas predichas en la Etapa 3
    %.supervisado ='si' o 'no' (si el metodo de clasificacion fue supervisado [SVM, KNN] o no [NMF])


    % Asegurar formato columna
    true_labels = true_labels(:);
    cluster_labels = cluster_labels(:);

    % Convertir a numéricos si son cell/string
    if iscell(true_labels) || isstring(true_labels)
        [~, ~, true_labels] = unique(true_labels);
    end
    if iscell(cluster_labels) || isstring(cluster_labels)
        [~, ~, cluster_labels] = unique(cluster_labels);
    end

    % Matriz de contingencia
    contingency = confusionmat(true_labels, cluster_labels);

    % Totales
    n = sum(contingency(:));
    sum_rows = sum(contingency, 2);
    sum_cols = sum(contingency, 1);

    % Adjusted Rand Index
    comb_c = @(x) 0.5 * x .* (x - 1);  % versión segura y vectorizada

    tp    = sum(comb_c(contingency(:)));
    tp_fp = sum(comb_c(sum_rows));
    tp_fn = sum(comb_c(sum_cols));

    expected_index = (tp_fp * tp_fn) / max(comb_c(n), eps);
    max_index = (tp_fp + tp_fn) / 2;
    ARI = (tp - expected_index) / max((max_index - expected_index), eps);

    % Normalized Mutual Information 
    Pij = contingency / n;
    Pi = sum_rows / n;
    Pj = sum_cols / n;

    % Entropías
    H_true = -sum(Pi .* log2(Pi + eps));
    H_pred = -sum(Pj .* log2(Pj + eps));

    % Información mutua
    MI = 0;
    for i = 1:size(contingency,1)
        for j = 1:size(contingency,2)
            if Pij(i,j) > 0
                MI = MI + Pij(i,j) * log2(Pij(i,j) / (Pi(i)*Pj(j)));
            end
        end
    end

    NMI = MI / sqrt(H_true * H_pred + eps);

    % V-Measure, Homogeneidad y Completitud 
    H_given_K = H_true - MI;
    H_given_C = H_pred - MI;

    homogeneity = 1;
    if H_true > 0
        homogeneity = 1 - H_given_K / H_true;
    end

    completeness = 1;
    if H_pred > 0
        completeness = 1 - H_given_C / H_pred;
    end

    if (homogeneity + completeness) == 0
        V_measure = 0;
    else
        V_measure = 2 * (homogeneity * completeness) / (homogeneity + completeness);
    end
end
