function [OS, Similitudes] = overall_sim(cluster_doc, M)
    if isempty(M)
        error('La matriz no puede estar vacía');
    end

    Similitudes = [];
    
    for i = 1:numel(cluster_doc)
        idx = cluster_doc{i};
        if numel(idx) < 2
            continue;  % saltar clústeres vacíos o con un solo elemento
        end

        % Columnas de los documentos en el clúster
        A = M(:, idx);

        % Centroide del clúster
        centroide = mean(A, 2);

        % Distancias euclídeas de cada documento al centroide
        difs = A - centroide;
        dists = vecnorm(difs);  % una distancia por documento

        % Promedio de las distancias al centroide
        Similitudes(end+1) = mean(dists);
    end

    OS = mean(Similitudes);  % promedio de todas las cohesiones
end
