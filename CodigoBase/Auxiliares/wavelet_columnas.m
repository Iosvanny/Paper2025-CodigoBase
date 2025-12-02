function W = wavelet_columnas(A, nivel, wavelet)
    %Esta función aplica la transformada wavelet discreta (DWT) a cada columna de A, obteniéndose la matriz W

    %INPUT
    %.A = La matriz en cuestión
    %.nivel = Nivel de descomposición de la wavelet
    %.wavelet = Tipo de wavelet

    [m, n] = size(A);
    
    % Ajustar filas a potencia de 2 por reflexión
    A_ajustada = matriz_reflexion(A);
    nueva_m = size(A_ajustada, 1);

    % Verificar que el nivel de descomposición sea válido
    max_nivel = floor(log2(nueva_m));
    if nivel > max_nivel
        error(['Nivel demasiado alto. Debe ser <= ', num2str(max_nivel)]);
    end

    % Obtener tamaño de coeficientes en la primera columna
    [C0, ~] = wavedec(A_ajustada(:, 1), nivel, wavelet);
    lenC = length(C0);

    % Inicializar matriz de salida con tamaño correcto
    A_wavelet = zeros(lenC, n);

    for j = 1:n
        [C, ~] = wavedec(A_ajustada(:, j), nivel, wavelet);

        % Verificación de consistencia
        if length(C) ~= lenC
            error("Inconsistencia en tamaño de coeficientes para la columna %d", j);
        end

        A_wavelet(:, j) = C;
    end

    W = A_wavelet;
end


