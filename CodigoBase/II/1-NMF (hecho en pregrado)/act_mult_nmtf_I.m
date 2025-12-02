function [A, S, X, res, t, it, vector_error] = act_mult_nmtf_I(Y, A_0, S_0, X_0, max_it, tol)
% Método de Actualización Multiplicativa I para NMTF (GPU)
% INPUT:  Y, A_0, S_0, X_0, max_it, tol
% OUTPUT: A, S, X, res, t, it, vector_error

    if any(Y(:) < 0)
        error('La matriz Y tiene elementos negativos.');
    end

    tic;

    % Mover datos a GPU si está disponible
    if gpuDeviceCount > 0
        if issparse(Y)
            Y = full(Y);
        end
        Y = gpuArray(Y);
        A = gpuArray(A_0);
        S = gpuArray(S_0);
        X = gpuArray(X_0);
    else
        A = A_0;
        S = S_0;
        X = X_0;
    end

    epsilon = 1e-9;
    vector_error = zeros(1, max_it, 'like', Y);  % en GPU si aplica

    for i = 1:max_it
        % Guardar copia anterior para delta
        A_old = A;
        S_old = S;
        X_old = X;

        % Actualización A
        Xt = X'; St = S';
        A_num = Y * Xt * St;
        ASX = A * S * X;
        A_den = ASX * Xt * St + epsilon;
        A = A .* (A_num ./ A_den);

        %Actualización X
        At = A'; St = S';
        X_num = St * At * Y;
        AS = A * S;
        X_den = AS' * AS * X + epsilon;
        X = X .* (X_num ./ X_den);

        %Actualización S
        S_num = At * Y * Xt;
        AAt = At * A;
        XXt = X * Xt;
        S_den = AAt * S * XXt + epsilon;
        S = S .* (S_num ./ S_den);

        %Cálculo reconstrucción y error
        ASX = A * S * X;
        delta = norm(ASX - A_old * S_old * X_old, 'fro');
        error_val = norm(Y - ASX, 'fro');
        vector_error(i) = error_val;

        % Criterio de parada
        if delta < tol
            break;
        end
    end

    %Salidas
    A = gather(A);
    S = gather(S);
    X = gather(X);
    res = gather(Y - A * S * X);
    vector_error = gather(vector_error(1:i));
    it = i;
    t = toc;
end

