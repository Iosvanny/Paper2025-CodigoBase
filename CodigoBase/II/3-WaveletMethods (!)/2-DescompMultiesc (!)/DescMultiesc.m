function [Mreducida, terminos_eliminados, error_relativo] = DescMultiesc(M, nivel, wavelet, threshold_frac)
    % Optimizada para GPU y Parallel Pool sin conflictos de parfor
    tic;
    fprintf('Descomposición Multiescala 2D (Optimizada GPU/ParPool)...\n');

    if issparse(M)
        M = full(M);
    end
    useGPU = gpuDeviceCount > 0;

    % Reordenar por TCF
    orden_tcf = TermCodFunc(M);
    Mordenada = M(orden_tcf, :);

    if useGPU
        Mordenada = gpuArray(Mordenada);
    end

    % DWT 2D
    try
        [C, S] = wavedec2(Mordenada, nivel, wavelet);
    catch
        warning('Error en wavedec2 con la wavelet "%s".', wavelet);
        Mreducida = M;
        terminos_eliminados = [];
        error_relativo = NaN;
        return;
    end

    % Precalcular índices para cada nivel
    coefIndexH = cell(nivel,1);
    coefIndexV = cell(nivel,1);
    coefIndexD = cell(nivel,1);

    idxTemp = 0;
    for i = 1:nivel
        [H, V, D] = detcoef2('all', C, S, i);

        idx_H = idxTemp + (1:numel(H)); idxTemp = idxTemp + numel(H);
        idx_V = idxTemp + (1:numel(V)); idxTemp = idxTemp + numel(V);
        idx_D = idxTemp + (1:numel(D)); idxTemp = idxTemp + numel(D);

        coefIndexH{i} = idx_H;
        coefIndexV{i} = idx_V;
        coefIndexD{i} = idx_D;
    end

    % Calcular máscaras (GPU: for / CPU: parfor)
    maskHCells = cell(nivel,1);
    maskVCells = cell(nivel,1);
    maskDCells = cell(nivel,1);

    if useGPU
        for i = 1:nivel
            [H, V, D] = detcoef2('all', C, S, i);
            max_val = max([max(abs(H(:))), max(abs(V(:))), max(abs(D(:)))]);
            threshold = threshold_frac * max_val;

            maskHCells{i} = abs(H) < threshold;
            maskVCells{i} = abs(V) < threshold;
            maskDCells{i} = abs(D) < threshold;
        end
    else
        if isempty(gcp('nocreate'))
            parpool;
        end

        parfor i = 1:nivel
            [H, V, D] = detcoef2('all', C, S, i);
            max_val = max([max(abs(H(:))), max(abs(V(:))), max(abs(D(:)))]);
            threshold = threshold_frac * max_val;

            maskHCells{i} = abs(H) < threshold;
            maskVCells{i} = abs(V) < threshold;
            maskDCells{i} = abs(D) < threshold;
        end
    end

    % Aplicar máscaras fuera del bucle
    C_umbralizado = C;
    for i = 1:nivel
        C_umbralizado(coefIndexH{i}(maskHCells{i})) = 0;
        C_umbralizado(coefIndexV{i}(maskVCells{i})) = 0;
        C_umbralizado(coefIndexD{i}(maskDCells{i})) = 0;
    end

    % Reconstrucción
    Mrec_ordenada = waverec2(C_umbralizado, S, wavelet);
    Mrec_ordenada = Mrec_ordenada(1:size(M,1), 1:size(M,2));

    if useGPU
        Mrec_ordenada = gather(Mrec_ordenada);
    end

    % Revertir orden
    Mrec = zeros(size(M));
    Mrec(orden_tcf, :) = Mrec_ordenada;

    % Error relativo
    error_relativo = norm(M - Mrec, 'fro') / norm(M, 'fro');

    % Eliminar términos irrelevantes
    Maux = max(floor(Mrec), 0);
    suma_filas = sum(Maux, 2);
    terminos_eliminados = find(suma_filas == 0);
    Maux(terminos_eliminados, :) = [];

    Mreducida = Maux;

    % fprintf('Tiempo total: %.2f segundos\n', toc);
end


