function term_classes_relabel = aplicar_munkres_a_terminos(term_classes, doc_classes_original, doc_classes_new)
    % Aplica la reasignación de clases de documentos (Munkres) a los términos
    % y lanza un warning si hay clases no mapeadas en term_classes.

    % Asegurar vectores columna y tipo double
    term_classes = double(term_classes(:));
    doc_classes_original = double(doc_classes_original(:));
    doc_classes_new = double(doc_classes_new(:));

    % Clases únicas ordenadas
    clases_orig = unique(doc_classes_original);
    clases_nuev = unique(doc_classes_new);

    % Crear mapa de reasignación
    k = length(clases_orig);
    class_map = containers.Map('KeyType', 'double', 'ValueType', 'double');
    for i = 1:k
        class_map(double(clases_orig(i))) = double(clases_nuev(i));
    end

    % Inicializar y aplicar mapeo con verificación
    term_classes_relabel = zeros(size(term_classes));
    clases_no_mapeadas = [];

    for i = 1:length(term_classes)
        clase = term_classes(i);
        if isKey(class_map, clase)
            term_classes_relabel(i) = class_map(clase);
        else
            term_classes_relabel(i) = clase;
            clases_no_mapeadas(end+1) = clase; %#ok<AGROW>
        end
    end

    % Emitir warning si hubo clases no mapeadas
    if ~isempty(clases_no_mapeadas)
        clases_unicas = unique(clases_no_mapeadas);
        warning('Hay clases en term_classes que no están en doc_classes_original: %s', mat2str(clases_unicas));
    end
end

