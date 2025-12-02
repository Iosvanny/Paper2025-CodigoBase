function K = compute_kernel_matrix(docs, a, b)
    %Esta función calcula la matriz kernel para el SVM de funciones
    
    %INPUT
    %.docs = representación de los documentos en L2 (funciones)
    %.a = límite inferior de integración
    %.b = límite superior de integración

    n = numel(docs);
    K = zeros(n);
    for i = 1:n
        for j = i:n
            k_val = integral(@(x) docs{i}(x) .* docs{j}(x), a, b);
            K(i, j) = k_val;
            K(j, i) = k_val;
        end
    end
end
