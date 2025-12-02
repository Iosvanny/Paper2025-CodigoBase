function k = wavelet_kernel_functional(x, y, sigma, type)
    %Esta función calcula el wavelet kernel

    %INPUT
    %.x = vector X
    %.y = vector Y
    %.sigma = Parámetro de escala s>0 (0.1<s<5)
    %.type: tipo de wavelet ('haar' 'sym4' 'morlet'  'coif1' 'db4' 'coif3' 'mexican_hat')

    persistent wavelet_cache

    if sigma <= 0 || ~isfinite(sigma)
        error('Sigma debe ser positivo y finito.');
    end

    r = (x - y) / sigma;
    r = max(min(r, 10), -10);  % limitar r

    switch lower(type)
        case 'morlet'
            v = cos(1.75 * r) .* exp(-r.^2 / 2);

        case 'mexican_hat'
            v = (1 - r.^2) .* exp(-r.^2 / 2);

        case 'haar'
            v = zeros(size(r));
            v(r >= 0 & r < 0.5) = 1;
            v(r >= 0.5 & r < 1) = -1;

        otherwise
            % Cache de wavelet
            if ~isfield(wavelet_cache, type)
                [psi, x_vals] = wavefun(type, 4);  % nivel 4
                [x_vals_unique, idx] = unique(x_vals, 'stable');
                psi_unique = psi(idx);
                [x_sorted, sort_idx] = sort(x_vals_unique);
                psi_sorted = psi_unique(sort_idx);

                wavelet_cache.(type).x = x_sorted;
                wavelet_cache.(type).psi = psi_sorted;
            end

            xv = wavelet_cache.(type).x;
            ps = wavelet_cache.(type).psi;

            % Interpolación en bloques
            v = zeros(size(r));
            block_size = 1000;
            num_blocks = ceil(length(r) / block_size);

            for b = 1:num_blocks
                idx = (b-1)*block_size + 1 : min(b*block_size, length(r));
                v(idx) = interp1(xv, ps, r(idx), 'linear', 0);
            end
    end

    if any(~isfinite(v))
        warning('El kernel %s devolvió valores no finitos. Reemplazando por cero.', type);
        v(~isfinite(v)) = 0;
    end

    k = prod(v);
end
