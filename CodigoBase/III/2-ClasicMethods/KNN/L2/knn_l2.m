function predicted_label = knn_l2(test_doc, train_docs, train_labels, k, a, b)
    %Clasificador KNN para funciones mediante distancia L^2.
    
    %INPUT:
    %.test_doc = Función que deseas clasificar
    %.train_docs = Cell array de function handles (uno por documento de entrenamiento)
    %.train_labels = Vector de etiquetas correspondiente a train_docs
    %.k = Número de vecinos a considerar
    %.a, b = Extremos del intervalo [a, b] sobre el cual se integra
    
    n = numel(train_docs);           % Número de documentos de entrenamiento
    distances = zeros(n, 1);         % Vector para guardar distancias

    % Calcular distancia L^2 entre test_doc y cada función de entrenamiento
    for i = 1:n
        distances(i) = l2_distance(test_doc, train_docs{i}, a, b);
    end

    % Ordenar por distancia y tomar los k índices más cercanos
    [~, idx] = sort(distances);
    nearest_labels = train_labels(idx(1:k));

    % Elegir la clase más frecuente entre los vecinos
    predicted_label = mode(nearest_labels);
end

