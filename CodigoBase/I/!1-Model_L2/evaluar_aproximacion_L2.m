function [errores, error_promedio,tiempo] = evaluar_aproximacion_L2(A, funciones_L2,l)
    % Evalúa la calidad de la representación funcional con respecto a la matriz original A
    % INPUTS:
    % A             = matriz original TF-IDF (m x n)
    % funciones_L2  = salida de Modelo_L2: cell array de funciones

    tic;
    [m, n] = size(A);
    xq = linspace(1, l, l);    % se usa todo el dominio
    errores = zeros(1, n);     % error por documento

    for j = 1:n
        f = funciones_L2{j};
        fx = f(xq);                        % función evaluada
        vec = full(A(1:l, j))';             % vector original (fila)
        errores(j) = norm(fx - vec, 2) / sqrt(l);  % error L2 normalizado
    end

    error_promedio = mean(errores);
    tiempo=toc;
end


