function k = wavelet_kernel_general(x, y, sigma, type)
    %Esta función calcula el wavelet kernel

    %INPUT
    %.x = vector X
    %.y = vector Y
    %.sigma = Parámetro de escala s>0 (0.1<s<5)
    %.type: tipo de wavelet ('haar' 'sym4' 'morlet'  'coif1' 'db4' 'coif3' 'mexican_hat')
    x = full(x);
    y = full(y);

    % Verificar si estamos en GPU
    isGPU = isa(x, 'gpuArray') || isa(y, 'gpuArray');

    r = (x - y) ./ sigma;

    switch lower(type)
        case 'morlet'
            k = prod(cos(1.75 * r) .* exp(-r.^2 / 2));

        case 'mexican_hat'
            k = prod((1 - r.^2) .* exp(-r.^2 / 2));

        case 'haar'
            if isGPU
                error('La wavelet "haar" no es compatible con GPU. Usa CPU o elige otra wavelet.');
            end
            k = prod(arrayfun(@haar_wavelet_scalar, gather(r)));

        otherwise
            if isGPU
                error('Wavelet "%s" no es compatible con GPU. Usa CPU o cambia a "morlet" o "mexican_hat".', type);
            end
            k = prod(arrayfun(@(z) generic_wavelet_scalar(z, type), gather(r)));
    end
end

function val = haar_wavelet_scalar(x)
    % Evaluación de la wavelet de Haar
    if x >= 0 && x < 0.5
        val = 1;
    elseif x >= 0.5 && x < 1
        val = -1;
    else
        val = 0;
    end
end

function val = generic_wavelet_scalar(x, wname)
    % Evaluación por interpolación de cualquier wavelet soportada por wavefun
    persistent wavelet_cache

    if isempty(wavelet_cache) || ~isfield(wavelet_cache, wname)
        [psi, x_vals] = wavefun(wname, 10);
        [x_vals_unique, idx] = unique(x_vals, 'stable');
        psi_unique = psi(idx);
        wavelet_cache.(wname).x = x_vals_unique;
        wavelet_cache.(wname).psi = psi_unique;
    end

    x_data = wavelet_cache.(wname).x;
    y_data = wavelet_cache.(wname).psi;

    val = interp1(x_data, y_data, x, 'linear', 0);  % extrapolación a 0
end
