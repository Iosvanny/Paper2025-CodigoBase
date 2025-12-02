function entropy_value = Entropy(true_labels, cluster_labels)

    % true_labels: Vector con las etiquetas reales (tamaño m x 1)
    % cluster_labels: Vector con las etiquetas de clúster (tamaño m x 1)
    
    % if iscell(cluster_labels)
    %     cluster_labels=make_YPred_from_agrup(cluster_labels);
    % end
    

    % Obtener las clases únicas y los clústeres únicos
    unique_classes = unique(true_labels);
    %unique_clusters = unique(cluster_labels);
    unique_clusters = cluster_labels;

    % Número total de elementos
    N = length(true_labels);

    % Inicializar la entropía
    entropy_value = 0;

    % Calcular la entropía para cada clúster
    for k = 1:numel(unique_clusters)
        % Obtener los índices de los elementos en el clúster k
        if iscell(cluster_labels)
            cluster_indices = strcmp(cluster_labels, unique_clusters{k});
        else
            cluster_indices = (cluster_labels == unique_clusters(k));
        end



        % Tamaño del clúster k
        cluster_size = sum(cluster_indices);

        % Calcular la proporción de cada clase en el clúster k
        cluster_entropy = 0;
        for j = unique_classes'
            
            if iscell(true_labels)
                class_count = sum(strcmp(true_labels(cluster_indices), j));
            else
                class_count = sum(true_labels(cluster_indices) == j);
            end


            if class_count > 0
                P_jk = class_count / cluster_size;
                cluster_entropy = cluster_entropy - P_jk * log2(P_jk);
            end
        end

        % Ponderar la entropía del clúster por su tamaño
        entropy_value = entropy_value + (cluster_size / N) * cluster_entropy;
    end
end
