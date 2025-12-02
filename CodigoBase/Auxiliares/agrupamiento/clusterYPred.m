function cluster_doc = clusterYPred(YPred)
    %Esta función genera clústeres a partir de un array de clasificación

    %INPUT
    %.YPred = array con la clasificación de XTest

    n = numel(YPred);
    classes = unique(YPred);
    c = numel(classes);

    cluster_doc = cell(1, c);

    if isstring(classes)
        for j = 1:c
            cluster_doc{j} = find(YPred == classes(j));
        end
    elseif isnumeric(classes)
        for j = 1:c
            cluster_doc{j} = find(YPred == classes(j));
        end
    elseif iscell(classes)
        for j = 1:c
            cluster_doc{j} = find(strcmp(YPred, classes{j}));
        end
    else
        error('Tipo de dato de YPred no soportado');
    end
end


