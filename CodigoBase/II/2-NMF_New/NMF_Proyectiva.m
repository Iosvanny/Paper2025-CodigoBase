function [W, H, res, vector_error] = NMF_Proyectiva_Correcta(M, r, max_iter, tolerance)
    %Método de NMF Proyectiva (GPU)

    %INPUT
    %.M = matriz a factorizar
    %.r = rango interno
    %.max_iter = # máximo de iternaciones 
    %.tolerance = tolerancia al error entre iteraciones consecutivas 

    fprintf('Algoritmo NMF-Proyectiva (GPU) iniciado\n');
    tic;
    
    % Inicialización
    [W,~,~]=Inic_NNDSVD(M,r);

    %Migrar a GPU
    use_gpu = gpuDeviceCount > 0;
    if use_gpu
        if issparse(M), M = full(M); end
        M = gpuArray(M);
        W=gpuArray(W);
    end

    [m, n] = size(M);
    vector_error = zeros(1, max_iter, 'like', M);

    % W = rand(m, r, 'like', M);  % inicialización en CPU o GPU

    for iter = 1:max_iter
        W_old = W;

        num   = M * (M' * W);
        denom = W * (W' * M * M' * W) + eps;

        W = W .* (num ./ denom);

        % Normalización por columna
        for k = 1:r
            W(:,k) = W(:,k) / (norm(W(:,k)) + eps);
        end

        % Error de reconstrucción proyectiva
        M_hat = W * (W' * M);
        vector_error(iter) = norm(M - M_hat, 'fro');

        % Convergencia por cambio en W
        delta_W = norm(W - W_old, 'fro');
        if delta_W < tolerance
            fprintf('Tolerancia alcanzada en iteración %d.\n', iter);
            break;
        end
    end

    % Resultado final
    H = W' * M;
    res = M - W * H;

    %Devolver a CPU
    W = gather(W);
    H = gather(H);
    res = gather(res);
    vector_error = gather(vector_error);

    fprintf('Tiempo total: %.4f segundos\n', toc);
end
