function [accuracy, cluster_labels_opt, cluster_labels_opt_idx] = accuracy_func(true_labels, YPredicted, supervisado)
    % Esta función calcula la exactitud y aplica el algoritmo de Munkres en caso "no supervisado"
    % Optimizada para usar Parallel Pool y GPU
    
    % INPUT
    % .true_labels = Etiquetas reales
    % .YPredicted = Etiquetas predichas en la Etapa 3
    % .supervisado = 'si' o 'no'

    % Asegurar vectores columna
    true_labels = true_labels(:);
    YPredicted  = YPredicted(:);
    clases      = unique(true_labels);

    % Caso supervisado (comparación directa)
    if strcmp(supervisado, 'si')
        accuracy              = sum(string(true_labels) == string(YPredicted)) / numel(true_labels) * 100;
        cluster_labels_opt    = YPredicted;
        cluster_labels_opt_idx = [];
        return;
    end

    % Convertir a índices numéricos
    [~, ~, true_idx]    = unique(true_labels);
    [~, ~, cluster_idx] = unique(YPredicted);

    num_classes  = max(true_idx);
    num_clusters = max(cluster_idx);
    n            = length(true_idx);

    % Intentar usar GPU 
    useGPU = (gpuDeviceCount > 0);
    if useGPU
        true_idx_gpu    = gpuArray(true_idx);
        cluster_idx_gpu = gpuArray(cluster_idx);
        confMat_gpu     = gpuArray.zeros(max(num_classes, num_clusters));
        
        % Construcción de matriz de confusión en GPU
        for i = 1:n
            confMat_gpu(cluster_idx_gpu(i), true_idx_gpu(i)) = confMat_gpu(cluster_idx_gpu(i), true_idx_gpu(i)) + 1;
        end
        confMat = gather(confMat_gpu); % Regresar a CPU para Munkres
    else
        % Usar Parallel Pool 
        tempConf = zeros(num_classes, num_clusters, n);
        idxPairs = [cluster_idx, true_idx];

        parfor i = 1:n
            ci = idxPairs(i,1);
            ti = idxPairs(i,2);
            localConf = zeros(num_classes, num_clusters);
            localConf(ci, ti) = 1;
            tempConf(:,:,i) = localConf;
        end

        confMat = sum(tempConf, 3);
    end

    % Matriz de costos
    costMat = max(confMat(:)) - confMat;

    % Asignación óptima con Munkres
    assignment = munkres(costMat);

    % Calcular coincidencias correctas
    validAssign = assignment(assignment > 0);
    rowsAssign  = find(assignment > 0);
    total_correct = sum(arrayfun(@(r,c) confMat(r,c), rowsAssign, validAssign));

    % Exactitud
    accuracy = total_correct / n * 100;

    % Reconstruir etiquetas corregidas
    cluster_labels_opt_idx = zeros(size(cluster_idx));
    for i = 1:length(assignment)
        if assignment(i) > 0
            cluster_labels_opt_idx(cluster_idx == i) = assignment(i);
        end
    end

    % Convertir a la misma clase de entrada si eran categorías
    if iscategorical(true_labels)
        cluster_labels_opt = categorical(cluster_labels_opt_idx);
    else
        cluster_labels_opt = clases(cluster_labels_opt_idx);
    end
end

