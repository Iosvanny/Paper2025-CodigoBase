function [W, H, res_norm, t, it, vector_error] = act_mult_nmf_I(X, W_0, H_0, max_it, tol)
    % Método de Actualización Multiplicativa I para NMF (GPU)
    % Entrada: X, W_0, H_0, max_it, tol
    % Salida:  W, H, res_norm, t, it, vector_error

    if any(X(:) < 0)
        error('La matriz a factorizar tiene elementos negativos.');
    end

    tic;

    %Migrar a GPU
    use_gpu = gpuDeviceCount > 0;
    if use_gpu
        if issparse(X), X = full(X); end
        X = gpuArray(X);
        W = gpuArray(W_0);
        H = gpuArray(H_0);
    else
        W = W_0;
        H = H_0;
    end

    epsilon = 1e-9;
    vector_error = zeros(1, max_it, 'like', X);

    W_old = W;
    H_old = H;

    for i = 1:max_it
        % Actualización multiplicativa
        WHHt = max(W * H * H', epsilon);
        W = W .* ((X * H') ./ WHHt);

        WtW = W' * W;
        WtX = W' * X;
        H = H .* (WtX ./ max(WtW * H, epsilon));

        % Criterio de parada
        delta = norm(W * H - W_old * H_old, 'fro');
        vector_error(i) = norm(X - W * H, 'fro');

        if delta < tol
            break;
        end

        W_old = W;
        H_old = H;
    end

    %Salidas
    W = gather(W);
    H = gather(H);
    res = gather(X - W * H);
    res_norm = norm(res, 'fro');
    vector_error = gather(vector_error(1:max_it));
    t = toc;
    it = i;
end

