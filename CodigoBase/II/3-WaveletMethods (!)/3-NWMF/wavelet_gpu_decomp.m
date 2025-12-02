function C_gpu = wavelet_gpu_decomp(signal, wavelet_type, level)
%WAVELET_GPU_DECOMP Descomposición wavelet discreta en GPU sin wavedec
%   C_gpu = wavelet_gpu_decomp(signal, wavelet_type, level)
%   signal       : vector de entrada (CPU o GPU)
%   wavelet_type : tipo de wavelet ('haar', 'db4', etc.)
%   level        : nivel de descomposición
%   C_gpu        : coeficientes concatenados en GPU

    % Asegurar vector columna
    signal = signal(:);

    % Detectar si está en GPU
    use_gpu = isa(signal, 'gpuArray');

    % Obtener filtros de la wavelet
    [Lo_D, Hi_D] = wfilters(wavelet_type);
    if use_gpu
        Lo_D = gpuArray(Lo_D);
        Hi_D = gpuArray(Hi_D);
    end

    approx = signal;
    coeffs = cell(level+1, 1);

    % Descomposición iterativa
    for lvl = 1:level
        % Convolución paso bajo y alto
        a = conv(approx, Lo_D, 'same');
        d = conv(approx, Hi_D, 'same');

        % Downsampling (tomar cada 2)
        a = a(1:2:end);
        d = d(1:2:end);

        % Guardar detalle
        coeffs{lvl} = d;

        % Aproximación para siguiente nivel
        approx = a;
    end

    % Guardar última aproximación
    coeffs{level+1} = approx;

    % Concatenar todos coeficientes en GPU
    C_gpu = vertcat(coeffs{:});
end
