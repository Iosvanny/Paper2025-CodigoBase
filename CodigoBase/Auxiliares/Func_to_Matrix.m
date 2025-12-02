function M=Func_to_Matrix(X,m)
    %Esta función devuelve la evaluación de las funciones documentos de L2
    %en cada punto entero del intervalo [1,m] y lo representa en forma matricial

    %INPUT
    %.X = cell con las funciones de L2
    %.m = # de términos del corpus (# filas)

    k = numel(X);                      % Número de funciones
    x = linspace(1, m, m)';            % Vector columna de m puntos
    M = zeros(m, k);                   % Matriz resultado m x k
    
    for j = 1:k
        M(:, j) = X{j}(x);         % Evalúa función j en todo x
    end
end