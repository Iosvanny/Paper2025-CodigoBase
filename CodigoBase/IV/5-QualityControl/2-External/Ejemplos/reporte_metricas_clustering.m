function metricas = reporte_metricas_clustering(true_labels, cluster_labels)
    % Aseguramos formato columna
    true_labels = true_labels(:);
    cluster_labels = cluster_labels(:);

    % Si cluster_labels es cell (como salida de clusterYPred), convertir
    if iscell(cluster_labels) && ~iscellstr(cluster_labels)
        cluster_labels = make_YPred_from_agrup(cluster_labels);
    end

    % Métricas internas 
    [precision_value, recall_values, f1_score, purity_value] = clustering_metrics(true_labels, cluster_labels);

    % Métricas externas 
    [ARI, NMI, V_measure] = clustering_external_metrics(true_labels, cluster_labels);

    % Crear tabla resumen 
    nombres_metricas = {
        'Precisión Global';
        'Recall Promedio';
        'F1-score';
        'Pureza';
        'Adjusted Rand Index';
        'Normalized Mutual Information';
        'V-measure'
    };

    valores_metricas = [
        precision_value;
        mean(recall_values);
        f1_score;
        purity_value;
        ARI;
        NMI;
        V_measure
    ];

    metricas = table(valores_metricas, 'RowNames', nombres_metricas);
end
