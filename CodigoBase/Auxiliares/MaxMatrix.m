function [maximo, fila, columna]=MaxMatrix(A)
    %Esta función devuelve el elemento máximo de una matriz, así como sus coordenadas

    %INPUT
    %.A = La matriz en cuestión

    [maximo, linear_idx] = max(A(:));
    [fila, columna] = ind2sub(size(A), linear_idx);
end