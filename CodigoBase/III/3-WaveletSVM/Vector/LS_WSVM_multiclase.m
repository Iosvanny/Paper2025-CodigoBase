function [XTest_cpu, YTest_cpu, YPredicted_cpu, Accuracy, tiempo] = LS_WSVM_multiclase(X, Y, percent_test, wavelet_type, num_classes, sigma, gamma)
    % Esta función realiza la clasificación multiclase con LS-SVM y kernel wavelet usando una matriz TF-IDF con términos en filas y documentos en columnas

    % INPUT
    %.X = Matriz de datos TFIDF
    %.Y = Etiquetas 
    %.percent_test = % de los datos para el test de clasificacion WSVM (100-based)
    %.wavelet_type= Tipo de wavelet ('haar' 'sym4' 'morlet'  'coif1' 'db4' 'coif3' 'mexican_hat')
    %.num_classes: Número de clases
    %.sigma_WSVM = Parámetro de escala s>0 (0.1<s<5)
    %.gamma_WSVM = Parámetro de regularización del LS-SVM g>0 {0.01,0.1,1,10,100,1000,...}

    tic;
    fprintf('Algoritmo LS-WSVM Multiclase (CPU ➜ GPU ➜ CPU) iniciado...\n');

    % Validar si usar GPU: solo permitidas algunas wavelets
    use_gpu = gpuDeviceCount > 0 && ismember(lower(wavelet_type), {'morlet', 'mexican_hat'});

    % Split: entrenamiento/test
    rng(0);
    cv = cvpartition(Y, "HoldOut", percent_test / 100);
    XTrain_cpu = X(:, training(cv));
    YTrain_cpu = Y(training(cv), :);
    XTest_cpu = X(:, test(cv));
    YTest_cpu = Y(test(cv), :);

    classes = unique(Y);
    N = size(XTrain_cpu, 2);  % num entrenamiento
    M = size(XTest_cpu, 2);   % num test

    % --- Paso intermedio a GPU si aplica ---
    if use_gpu
        if issparse(XTrain_cpu), XTrain_cpu = full(XTrain_cpu); end
        if issparse(XTest_cpu),  XTest_cpu  = full(XTest_cpu);  end
        XTrain = gpuArray(XTrain_cpu);
        XTest = gpuArray(XTest_cpu);
    else
        XTrain = XTrain_cpu;
        XTest = XTest_cpu;
    end

    %% 1. Codificación One-vs-All
    Y_encoded = -ones(N, num_classes, 'like', XTrain);
    for k = 1:num_classes
        Y_encoded(strcmp(YTrain_cpu, classes(k)), k) = 1;
    end

    %% 2. Kernel Omega
    Omega = zeros(N, N, 'like', XTrain);
    for i = 1:N
        for j = i:N
            val = wavelet_kernel(XTrain(:, i), XTrain(:, j), sigma, wavelet_type);
            Omega(i, j) = val;
            Omega(j, i) = val;
        end
    end

    %% 3. Resolver LS-SVM
    Alpha = zeros(N, num_classes, 'like', XTrain);
    I = eye(N, 'like', XTrain);
    for k = 1:num_classes
        Alpha(:, k) = (Omega + (1 / gamma) * I) \ Y_encoded(:, k);
    end

    %% 4. Clasificación
    Yscores = zeros(M, num_classes, 'like', XTrain);
    for i = 1:M
        for k = 1:num_classes
            suma = 0;
            for j = 1:N
                suma = suma + Alpha(j, k) * wavelet_kernel(XTest(:, i), XTrain(:, j), sigma, wavelet_type);
            end
            Yscores(i, k) = suma;
        end
    end

    %% 5. Resultado en CPU
    Yscores_cpu = gather(Yscores);
    [~, idx] = max(Yscores_cpu, [], 2);
    YPredicted_cpu = classes(idx);
    Accuracy = sum(strcmp(YPredicted_cpu, YTest_cpu)) / numel(YTest_cpu) * 100;

    tiempo = toc;
    fprintf('Tiempo de ejecución: %.4f segundos\n', tiempo);

    % %% 6. Matriz de Confusión
    % figure('Name','Matriz de Confusión para LS-WSVM Multi-Clase (GPU opcional)','NumberTitle','off');
    % cm = confusionchart(YTest_cpu, YPredicted_cpu);
    % cm.RowSummary = 'row-normalized';
    % cm.ColumnSummary = 'column-normalized';
    % drawnow;
end


