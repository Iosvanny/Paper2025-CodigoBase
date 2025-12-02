function [W, H,res, vector_error] = CNMF(M, r, T, max_iter, tolerance)
    %Método de NMF Convolutiva (CPU)

    %INPUT
    %.M = matriz a factorizar
    %.r = rango interno
    %.T = TimeShift
    %.max_iter = # máximo de iternaciones 
    %.tolerance = tolerancia al error entre iteraciones consecutivas

    use_gpu = gpuDeviceCount > 0;

    if use_gpu
        fprintf('Algoritmo CNMF (GPU) iniciado\n');
        if issparse(M), M = full(M); end
        M = gpuArray(M);
    else
        fprintf('Algoritmo CNMF (CPU) iniciado (sin GPU)\n');
    end
    
    
    [m, n] = size(M);
    W_full = rand(m, r, T, 'like', M);  % W(:,:,tau)
    H = rand(r, n, 'like', M);
    
    vector_error = zeros(1, max_iter, 'like', M);
    M_prev = reconstruct_cnmf(W_full, H, T);

    for iter = 1:max_iter
        % Actualización de H
        H_num = zeros(r, n, 'like', M);
        H_den = zeros(r, n, 'like', M);

        for tau = 0:T-1
            M_tau = shift_matrix(M, tau);
            H_tau = shift_matrix(H, tau);
            W_tau = W_full(:,:,tau+1);

            H_num = H_num + W_tau' * M_tau;
            H_den = H_den + W_tau' * W_tau * H_tau;
        end

        H = H .* (H_num ./ (H_den + eps));

        % Actualización de W
        for tau = 0:T-1
            M_tau = shift_matrix(M, tau);
            H_tau = shift_matrix(H, tau);
            W_tau = W_full(:,:,tau+1);

            denom = W_tau * (H_tau * H_tau') + eps;
            W_full(:,:,tau+1) = W_tau .* ((M_tau * H_tau') ./ denom);
        end

        % Normalización L2 por columna de cada W_tau
        for tau = 1:T
            W_tau = W_full(:,:,tau);
            norms = sqrt(sum(W_tau.^2, 1));
            W_full(:,:,tau) = W_tau ./ (norms + eps);
        end

        % Chequeo de convergencia
        M_curr = reconstruct_cnmf(W_full, H, T);
        delta = norm(M_curr - M_prev, 'fro');
        
        vector_error(iter) = norm(M - M_curr, 'fro');

        if delta < tolerance
            fprintf('Convergencia alcanzada en iteración %d\n', iter);
            break;
        end

        M_prev = M_curr;
    end

    % Salida
    W = mean(W_full, 3);  % promediado sobre tau

    if use_gpu
        W = gather(W);
        H = gather(H);
    end

    res=M-W*H;

    fprintf('Ejecución completada.\n');
end

function M_shifted = shift_matrix(M, tau)
    [m, n] = size(M);
    M_shifted = zeros(m, n, 'like', M);
    if tau < n
        M_shifted(:, tau+1:end) = M(:, 1:end - tau);
    end
end

function M_reconstructed = reconstruct_cnmf(W, H, T)
    [m, r, ~] = size(W);
    [~, n] = size(H);
    M_reconstructed = zeros(m, n, 'like', H);
    for tau = 0:T-1
        H_tau = shift_matrix(H, tau);
        M_reconstructed = M_reconstructed + W(:,:,tau+1) * H_tau;
    end
end