function [OS, Silhouette_Index] = medidas_internas(cluster_doc, M,informacion)

    % cluster_doc: celda con índices de documentos por cluster
    % M: matriz de características (documentos en columnas)

    % Calcular Overall Similarity 
    [OS, Similitudes] = overall_sim(cluster_doc, M);

    % Calcular etiquetas para Silhouette 
    labels_index = make_YPred_from_agrup(cluster_doc);

    if issparse(M)
        M = full(M);
    end

    % Gráfico Silhouette
    nombre_graphsilhouette=string('Silhouettes: ')+string(informacion);
    figure('Name',nombre_graphsilhouette,'NumberTitle','on');
    %size(M')
    %size(labels_index')
    [S_Coeff, h] = silhouette(M', labels_index'); % Documentos como filas
    Silhouette_Index = mean(S_Coeff);

    % Tabla resumen
    fprintf('\n--- Métricas internas del agrupamiento ---\n\n');
    fprintf('*Overall_Similarity:       %.2f\n', OS);
    fprintf('*Índice_Silhouette:        %.4f\n', Silhouette_Index);
end
