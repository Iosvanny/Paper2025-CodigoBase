function B_spline = BSpline(A, orden, tipo)
    % Esta función genera una base de B-splines en [1, m].

    %INPUT
    %.A = Matriz TF-IDF (mxn).
    %.orden = Orden del B-spline (grado + 1).
    %.tipo (nudos) = 'uniforme' o 'abierto'.

    [m, ~] = size(A);
    x_nodos = linspace(1, m, m - orden + 2);

    switch tipo
        case {'uniforme', 'abierto'}
            knots = augknt(x_nodos, orden);
        otherwise
            error('Tipo de nudos no reconocido. Usa "uniforme" o "abierto".');
    end

    % Base spline con m funciones base
    B_spline = spmak(knots, eye(m));
end
