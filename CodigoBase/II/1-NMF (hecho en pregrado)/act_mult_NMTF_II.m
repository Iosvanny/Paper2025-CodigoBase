function [F, S, G_t, res, t, it, vector_error] = act_mult_nmtf_II(X, F_0, S_0, G_0, max_it, tol)
% Método de Actualización Multiplicativa II para NMTF (GPU)

    if any(X(:) < 0)
        error('La matriz X tiene elementos negativos.');
    end

    tic;

    %Migrar a GPU
    use_gpu = gpuDeviceCount > 0;
    if use_gpu
        if issparse(X), X = full(X); end
        X = gpuArray(X);
        F = gpuArray(F_0);
        S = gpuArray(S_0);
        G = gpuArray(G_0');
    else
        F = F_0;
        S = S_0;
        G = G_0';
    end

    epsilon = 1e-9;
    vector_error = zeros(1, max_it, 'like', X);

    % Precomputar transpuestas que no cambian
    X_t = X';

    % Reconstrucción inicial
    R_old = F * S * G';

    for i = 1:max_it
        %Actualización de G
        FS = F * S;                         % [n x r] * [r x k] = [n x k]
        Xt_FS = X_t * FS;                   % [m x n] * [n x k] = [m x k]
        GtG = G * G';                       % [m x k] * [k x m] = [m x m]
        G = G .* sqrt(Xt_FS ./ (GtG * Xt_FS + epsilon));

        %Actualización de F
        GS = G * S';                        % [m x k] * [k x r] = [m x r]
        X_GS = X * GS;                      % [n x m] * [m x r] = [n x r]
        FFt = F * F';                       % [n x r] * [r x n] = [n x n]
        F = F .* sqrt(X_GS ./ (FFt * X_GS + epsilon));

        %Actualización de S
        Ft = F';                            % [r x n]
        Gt = G';                            % [k x m]
        Ft_X = Ft * X;                      % [r x n] * [n x m] = [r x m]
        Ft_X_G = Ft_X * G;                  % [r x m] * [m x k] = [r x k]
        FtF = Ft * F;                       % [r x n] * [n x r] = [r x r]
        GtG = Gt * G;                       % [k x m] * [m x k] = [k x k]
        S = S .* sqrt(Ft_X_G ./ (FtF * S * GtG + epsilon));

        %Criterio de parada
        R_new = F * S * G';
        vector_error(i) = norm(X - R_new, 'fro');
        if norm(R_new - R_old, 'fro') < tol
            break;
        end
        R_old = R_new;
    end

    %Salidas
    F         = gather(F);
    S         = gather(S);
    G_t       = gather(G');
    res       = gather(X - F * S * G_t);
    vector_error = gather(vector_error(1:i));
    it        = i;
    t         = toc;
end
