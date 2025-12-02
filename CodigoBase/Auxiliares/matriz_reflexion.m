function A_ajustada = matriz_reflexion(A)
    %Esta función devuelve la reflexión por filas de una matriz A para que
    %tenga un # de filas que sea potencia de 2

    %INPUT
    %.A = matriz en cuestión

    % Obtener dimensiones de la matriz
    [m, n] = size(A); 
    
    % Encontrar la potencia de 2 más cercana mayor o igual a m
    nueva_m = 2^nextpow2(m);
    
    if nueva_m > m
        % Calcular cuántas filas faltan para llegar a la potencia de 2
        filas_faltantes = nueva_m - m;
        
        % Generar la reflexión: tomamos las filas finales en orden inverso
        reflejo = flipud(A(end-filas_faltantes+1:end, :)); 
        
        % Concatenar la matriz original con su reflejo
        A_ajustada = [A; reflejo];
    else
        % Si ya es potencia de 2, no hacemos nada
        A_ajustada = A;
    end
end

