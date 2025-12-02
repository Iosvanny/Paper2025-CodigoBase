function K_test = compute_test_kernel(test_docs, train_docs, a, b)
    %Esta función calcula la kernel de prueba para el SVM de funciones
    
    %INPUT
    %.test_docs = representación de los documentos en L2 (funciones) que se clasifican
    %.train_docs = representación de los documentos en L2 (funciones) para entrenamiento 
    %.a = límite inferior de integración
    %.b = límite superior de integración

    n_test = numel(test_docs);
    n_train = numel(train_docs);
    K_test = zeros(n_test, n_train);
    for i = 1:n_test
        for j = 1:n_train
            K_test(i,j) = integral(@(x) test_docs{i}(x) .* train_docs{j}(x), a, b);
        end
    end
end
