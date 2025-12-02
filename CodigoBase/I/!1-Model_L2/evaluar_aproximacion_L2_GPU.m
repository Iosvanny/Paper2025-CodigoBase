function [errores, error_promedio,tiempo] = evaluar_aproximacion_L2_GPU(A, funciones_L2, l)
    % Evalúa la calidad de la representación funcional con respecto a la matriz original A
    % usando GPU si está disponible
    %
    % INPUTS:
    % A             = matriz original TF-IDF (m x n)
    % funciones_L2  = salida de Modelo_L2: cell array de funciones
    % l             = longitud del dominio sobre el que se compara

    tic;
    use_gpu = gpuDeviceCount > 0;

    [~, n] = size(A);
    xq = linspace(1, l, l);

    if use_gpu
        xq = gpuArray(xq);
        A = gpuArray(full(A(1:l, :)));  % convertir una sola vez
        errores = zeros(1, n, 'gpuArray');
    else
        errores = zeros(1, n);
    end

    for j = 1:n
        f = funciones_L2{j};
        fx = f(xq);                  % función evaluada
        vec = A(1:l, j)';            % vector original
        errores(j) = norm(fx - vec, 2) / sqrt(l);  % error L2 normalizado
    end

    errores = gather(errores);  % llevar a CPU para salida final
    error_promedio = mean(errores);
    tiempo=toc;
end