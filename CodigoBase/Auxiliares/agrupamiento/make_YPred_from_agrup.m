function labels = make_YPred_from_agrup(cluster_doc)
    % Esta función reconstruye el vector de etiquetas (YPred) desde una agrupación por clústeres (cell o matriz)

    %INPUT
    %.cluster_doc = clusteres generados a partir del agrupamiento de XTest

    class(cluster_doc);
    if iscell(cluster_doc)
        n = sum(cellfun(@numel, cluster_doc));
        labels = zeros(1, n);  % inicializa vector de salida

        for i = 1:numel(cluster_doc)
            idx = cluster_doc{i};
            if isempty(idx)
                continue;
            end
            labels(idx) = i;
        end

    elseif isnumeric(cluster_doc)
        % cluster_doc es matriz numérica: cada fila es un clúster
        maxIndex = max(cluster_doc(:))
        labels = zeros(1, maxIndex);  % tamaño basado en índice más alto

        for i = 1:size(cluster_doc, 1)
            idx = cluster_doc(i, :);
            idx = idx(idx > 0);  % eliminar ceros si hay padding
            if isempty(idx)
                continue;
            end
            labels(idx) = i;
        end

    else
        error('cluster_doc debe ser cell o matriz numérica');
    end
end

