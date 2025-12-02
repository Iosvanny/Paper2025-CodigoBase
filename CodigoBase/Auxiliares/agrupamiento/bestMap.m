function new_labels = bestMap(true_labels, cluster_labels)
    %Esta función aplica el método de Munkres a la predicción obtenida (tiene sentido solo para el caso no supervisado, 
    % como NMF) ya que puede que no esté alineada con las clases existentes

    %INPUT
    %.true_labels = etiquetas reales
    %.cluster_labels = etiquetas predichas

    true_labels = double(grp2idx(categorical(true_labels)));
    cluster_labels = double(grp2idx(categorical(cluster_labels)));

    n = max(max(true_labels), max(cluster_labels));
    G = zeros(n);

    for i = 1:length(true_labels)
        G(true_labels(i), cluster_labels(i)) = G(true_labels(i), cluster_labels(i)) + 1;
    end

    % Algoritmo húngaro para emparejar clases y clusters
    cost = max(G(:)) - G;
    [~, assignment] = munkres(cost);

    new_labels = zeros(size(cluster_labels));
    for i = 1:length(assignment)
        new_labels(cluster_labels == i) = assignment(i);
    end

    new_labels = categorical(new_labels);
end
