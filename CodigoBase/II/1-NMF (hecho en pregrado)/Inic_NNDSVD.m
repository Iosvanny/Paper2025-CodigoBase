function [W, H, t] = Inic_NNDSVD(X, r)
    %Método de inicialización NNDSVD para NMF

    %INPUT
    %.X = matriz a factorizar
    %.k = rango interno

    tic;

    if any(X(:) < 0)
        error('La matriz X debe ser no negativa.');
    end

    use_gpu = gpuDeviceCount > 0;
    if use_gpu
        if issparse(X), X = full(X); end
        X = gpuArray(X);
    end

    [m, n] = size(X);
    [U, S, V] = svds(gather(X), r);

    % Verificar si el svds devolvió menos componentes
    real_r = size(S, 1);
    if real_r < r
        warning('El rango efectivo es menor que r. Se ajusta r = %d.', real_r);
        r = real_r;
    end

    if use_gpu
        U = gpuArray(U); S = gpuArray(S); V = gpuArray(V);
    end

    W = zeros(m, r, 'like', X);
    H = zeros(r, n, 'like', X);

    W(:,1) = sqrt(S(1,1)) * abs(U(:,1));
    H(1,:) = sqrt(S(1,1)) * abs(V(:,1)');

    for j = 2:r
        u = U(:, j); v = V(:, j);

        u_p = max(u, 0); u_n = max(-u, 0);
        v_p = max(v, 0); v_n = max(-v, 0);

        norm_up = norm(u_p); norm_un = norm(u_n);
        norm_vp = norm(v_p); norm_vn = norm(v_n);

        m_p = norm_up * norm_vp;
        m_n = norm_un * norm_vn;

        if m_p >= m_n
            W(:,j) = sqrt(S(j,j) * m_p) * (u_p / (norm_up + eps));
            H(j,:) = sqrt(S(j,j) * m_p) * (v_p / (norm_vp + eps))';
        else
            W(:,j) = sqrt(S(j,j) * m_n) * (u_n / (norm_un + eps));
            H(j,:) = sqrt(S(j,j) * m_n) * (v_n / (norm_vn + eps))';
        end
    end

    t = toc;

    W = gather(W); H = gather(H);
end
