function [W, H, wavelet_matrix_cpu, res, it, time] = nwmf(M, r, wavelet_type, level, max_iter, tol, metodonmf)
    % NWMF optimizada con soporte para GPU y Parallel Pool automático

    tic;
    fprintf('Algoritmo NWMF iniciado...\n');

    % Asegurar formato completo (no disperso)
    if issparse(M)
        M = full(M);
    end
    [m, n] = size(M);

    % Verificar GPU disponible
    use_gpu = gpuDeviceCount > 0;
    if use_gpu
        gpuInfo = gpuDevice();
        fprintf('GPU detectada: %s\n', gpuInfo.Name);
        M_gpu = gpuArray(M);
    else
        % Iniciar Parallel Pool si no existe
        poolobj = gcp('nocreate');
        if isempty(poolobj)
            fprintf('Iniciando Parallel Pool...\n');
            parpool('threads');  % Puedes usar 'local' también
        end
        fprintf('Usando procesamiento paralelo en CPU\n');
    end

    % Preasignación de matriz wavelet
    wavelet_matrix = [];

    try
        if use_gpu
            % GPU: aplicar wavelet por columna
            for i = 1:n
                coeff = abs(wavelet_gpu_decomp(M_gpu(:, i), wavelet_type, level));
                if i == 1
                    m_wavelet = length(coeff);
                    wavelet_matrix_gpu = zeros(m_wavelet, n, 'like', coeff);
                end
                wavelet_matrix_gpu(:, i) = coeff;
            end
            wavelet_matrix = gather(wavelet_matrix_gpu);

        else
            % CPU: procesamiento paralelo por columnas
            temp_matrix = cell(1, n);
            parfor i = 1:n
                signal = M(:, i);
                try
                    coeff = abs(wavedec(signal, level, wavelet_type));
                catch
                    warning("Fallo en columna %d: se usará columna original.", i);
                    coeff = signal;
                end
                temp_matrix{i} = coeff;
            end

            % Unir columnas
            wavelet_matrix = cell2mat(temp_matrix);
        end
    catch ME
        warning("Error general en procesamiento wavelet: %s", ME.message);
        wavelet_matrix = M;
    end

    % Ajustar dimensiones
    wavelet_matrix_cpu = wavelet_matrix(1:m, :);

    % --- Factorización NMF ---
    [W, H, res, time, it, ~] = eval_nmf(wavelet_matrix_cpu, r, metodonmf, max_iter, 3, tol);

    % Recalcular residuo
    res = norm(wavelet_matrix_cpu - W * H, 'fro');

    fprintf('Tiempo total (NWMF): %.4f segundos\n', toc);
end
