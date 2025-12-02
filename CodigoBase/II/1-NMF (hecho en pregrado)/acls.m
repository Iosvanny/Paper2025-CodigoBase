function [w, h, res_norm, t, it, vector_error] = acls(X, W_0, l_W, l_H, max_it, tol)
    % Método ACLS para NMF (versión GPU compatible)
    
    tic;

    if any(X(:) < 0)
        error('La matriz a factorizar tiene elementos negativos.');
    end

    %Migrar a GPU
    use_gpu = gpuDeviceCount > 0;
    if use_gpu
        if issparse(X), X = full(X); end
        X = gpuArray(X);
        W = gpuArray(W_0);
    else
        W = W_0;
    end
    
    vector_error = zeros(1, max_it, 'like', X);

    [n, m] = size(X);
    r = size(W, 2);
    I = eye(r, 'like', X);

    W_old = W;
    H_old = zeros(r, m, 'like', X);

    for i = 1:max_it
        %Resolución matricial para H
        H = (W' * W + l_H * I) \ (W' * X);
        H = max(H, 0);  % Proyección a no-negativos

        %Resolución matricial para W
        T = (H * H' + l_W * I) \ (H * X');
        W = T';
        W = max(W, 0);  % Proyección a no-negativos

        %Evaluación del criterio de parada
        delta = norm(W * H - W_old * H_old, 'fro');
        vector_error(i) = norm(X - W * H, 'fro');

        if delta < tol
            break;
        end

        W_old = W;
        H_old = H;
    end

    %Salidas
    w = gather(W);
    h = gather(H);
    res = gather(X - W * H);
    res_norm = norm(res, 'fro');
    vector_error = gather(vector_error(1:max_it));
    it = i;
    t = toc;
end
