function [minimo, fila, columna]=MinMatrix(A)
    %Esta función devuelve el elemento mínimo de una matriz, así como sus coordenadas

    %INPUT
    %.A = La matriz en cuestión

    [minimo, linear_idx] = min(A(:));
    [fila, columna] = ind2sub(size(A), linear_idx);
end