function [cluster_doc, class_labels] = make_agrup_from_YPred(YPred)
    % Esta función agrupa los índices por clase y devuelve también las etiquetas únicas

    %INPUT
    %.YPred = array con la clasificación de XTest

    class_labels = unique(YPred);       % Clases únicas
    c = numel(class_labels);
    cluster_doc = cell(1, c);           % Inicializa salida

    for i = 1:c
        if iscell(YPred)
            idx = find(cellfun(@(x) isequal(x, class_labels{i}), YPred));
        else
            idx = find(YPred == class_labels(i));
        end
        cluster_doc{i} = idx';
    end

end

