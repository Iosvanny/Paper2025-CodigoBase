function [Mwav, Msig, tcf] = FuncCodDoc(M, decomposition, wavelet)
    %Aplica el metodo Funcion Codificadora de Documentos

    %INPUT
    %.M = TFIDF
    %.decomposition = nivel de descomposición de la wavelet
    %.wavelet = 'haar' 'db3' 'db4' 'sym4' 'sym6' 'coif1' 'coif3'

    fprintf('Método de Función de Codificación de Documento (FCD-GPU) iniciado...\n');
    tic;

    [m, n] = size(M);
    
    % Verificar si hay GPU disponible
    useGPU = (gpuDeviceCount > 0);
    
    % Convertir a full si es sparse
    if issparse(M)
        M = full(M);
    end

    % Mover a GPU si es posible
    if useGPU
        M_gpu = gpuArray(M);
    else
        warning('No hay GPU disponible. Ejecutando en CPU.');
        M_gpu = M;
    end

    % Llamar a TermCodFunc optimizada
    tcf = TermCodFunc(M_gpu);  % Reutiliza la versión GPU que ya te di

    % Seleccionar filas
    Msig_gpu = M_gpu(tcf, :);

    % Volver a CPU para wavelet_columnas si no admite GPU
    Msig = gather(Msig_gpu);  

    % Aplicar transformada wavelet
    Mwav = wavelet_columnas(Msig, decomposition, wavelet);  % Se asume CPU

    tiempo = toc;
    fprintf('Tiempo de ejecución: %.4f segundos\n', tiempo);
end
