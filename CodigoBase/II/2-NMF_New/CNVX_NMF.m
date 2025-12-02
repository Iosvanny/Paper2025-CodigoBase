function [W, H, res, vector_error] = CNVX_NMF(M, r, max_iter, tolerance)
    %Método de NMF Convexa (GPU)

    %INPUT
    %.M = matriz a factorizar
    %.r = rango interno
    %.max_iter = # máximo de iternaciones 
    %.tolerance = tolerancia al error entre iteraciones consecutivas

    fprintf('CNVX-NMF (GPU) iniciado\n');
    tic;
    
    [m, n] = size(M);

    % Inicialización
    % [W_conv,H,~]=Inic_NNDSVD(M,r);
    
    % Verificar GPU
    use_gpu = gpuDeviceCount > 0;
    if use_gpu
        if issparse(M), M = full(M); end
        M = gpuArray(M);
        % W_conv=gpuArray(W_conv);
        % H=gpuArray(H);
    end

    vector_error = zeros(1, max_iter, 'like', M);

    % Inicialización
    W_conv = normalize_rows(rand(n, r, 'like', M));  % A: n x r
    H = rand(r, n, 'like', M);                       % H: r x n
    
    % Reconstrucción inicial
    MW = M * W_conv;     % W = M*A → MW: m x r
    Y_prev = MW * H;     % Y: m x n

    for iter = 1:max_iter
        % Actualización de H
        H_num = MW' * M;                     % r x m * m x n = r x n
        H_den = (MW' * MW) * H + eps;        % r x r * r x n = r x n
        H = H .* (H_num ./ H_den);

        % Actualización de W_conv (A)
        MW_H = MW * H;                       % m x n
        W_num = M' * MW_H * H';              % n x m * m x n * n x r = n x r
        W_den = (M' * M * W_conv) * (H * H') + eps;  % n x n * n x r * r x r = n x r
        W_conv = W_conv .* (W_num ./ W_den);
        W_conv = normalize_rows(W_conv);     % A: filas con suma 1 (convexidad)

        % Reconstrucción actual y evaluación
        MW = M * W_conv;                     % m x r
        Y_curr = MW * H;                     % m x n

        delta = norm(Y_curr - Y_prev, 'fro');
        vector_error(iter) = norm(M - Y_curr, 'fro');

        if delta < tolerance
            fprintf('Convergencia alcanzada en iteración %d\n', iter);
            break;
        end

        Y_prev = Y_curr;
    end

    % Salidas
    W = gather(M * W_conv);         % W = M*A
    H = gather(H);
    res = gather(M - W * H);
    vector_error = gather(vector_error(1:iter));

    fprintf('Tiempo total: %.4f segundos\n', toc);
end

% Función auxiliar: normaliza filas de una matriz
function M = normalize_rows(M)
    M = M ./ (sum(M, 2) + eps);
end

