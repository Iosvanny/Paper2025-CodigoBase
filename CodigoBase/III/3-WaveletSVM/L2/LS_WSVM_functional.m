function [XTest, YTest, YPredicted, Accuracy,tiempo] = LS_WSVM_functional(Funcs, Labels, percent_test, wavelet_type, num_classes, sigma, gamma, m)
    %Esta función realiza la clasificación multiclase con LS-SVM y kernel wavelet usando funciones evaluadas (tipo handle)
    
    %INPUT
    %.Funcs: cell array de funciones (@handle), una por documento
    %.Labels: etiquetas (numéricas o string)
    %.percent_test: porcentaje del conjunto de prueba 
    %.wavelet_type: tipo de wavelet ('haar' 'sym4' 'morlet'  'coif1' 'db4' 'coif3' 'mexican_hat')
    %.num_classes: número de clases
    %.sigma = Parámetro de escala s>0 (0.1<s<5)
    %.gamma = Parámetro de regularización del LS-SVM g>0 {0.01,0.1,1,10,100,1000,...}
    %.m: # de términos del corpus (cantidad de filas)

    tic;
    fprintf('Algoritmo LS-WSVM (Funcional) iniciado...\n');

    Labels = string(Labels);

    %% Evaluar funciones en malla
    N = 2 * (m - 1);
    x = linspace(1, m, N);
    M = cellfun(@(f) f(x), Funcs, 'UniformOutput', false);
    M = vertcat(M{:});

    % Verificar finitud antes de normalizar
    if any(~isfinite(M(:)))
        error('La matriz M contiene valores NaN o Inf antes de normalizar.');
    end

    % Normalización con protección
    row_norms = vecnorm(M, 2, 2);
    if any(row_norms == 0)
        warning('Se detectaron vectores de norma cero. Ajustando.');
        row_norms(row_norms == 0) = eps;
    end
    M = M ./ row_norms;

    %% Partición en entrenamiento/prueba
    rng(0);
    cv = cvpartition(Labels, 'HoldOut', percent_test / 100);
    XTrain = M(training(cv), :);
    YTrain = Labels(training(cv));
    XTest = M(test(cv), :);
    YTest = Labels(test(cv));

    classes = unique(Labels);
    NTrain = size(XTrain, 1);
    NTest = size(XTest, 1);

    %% Codificación one-vs-all
    Y_encoded = -ones(NTrain, num_classes);
    for k = 1:num_classes
        Y_encoded(strcmp(YTrain, classes(k)), k) = 1;
    end

    %% Construcción del kernel Omega
    Omega = zeros(NTrain);
    for i = 1:NTrain
        for j = 1:NTrain
            val = wavelet_kernel_functional(XTrain(i,:), XTrain(j,:), sigma, wavelet_type);
            if ~isfinite(val)
                error('Valor no finito en Omega(%d,%d)', i, j);
            end
            Omega(i,j) = val;
        end
    end

    %% Resolución del sistema LS-SVM
    Alpha = zeros(NTrain, num_classes);
    for k = 1:num_classes
        A = Omega + (1/gamma) * eye(NTrain);
        if rcond(A) < 1e-12
            warning('Matriz mal condicionada en clase %d', k);
        end
        Alpha(:,k) = A \ Y_encoded(:,k);
    end

    %% Clasificación
    Yscores = zeros(NTest, num_classes);
    for i = 1:NTest
        for k = 1:num_classes
            s = 0;
            for j = 1:NTrain
                val = wavelet_kernel_functional(XTest(i,:), XTrain(j,:), sigma, wavelet_type);
                if ~isfinite(val)
                    warning('Valor no finito al clasificar punto %d', i);
                    val = 0;
                end
                s = s + Alpha(j,k) * val;
            end
            Yscores(i,k) = s;
        end
    end

    [~, idx] = max(Yscores, [], 2);
    YPredicted = classes(idx);

    tiempo=toc;
    %% Precisión y visualización
    Accuracy = sum(YPredicted == YTest) / numel(YTest) * 100;
    fprintf('Precisión: %.2f%%\n', Accuracy);
    fprintf('Tiempo de ejecución: %.4f segundos\n', tiempo);

    YTest = string(YTest);
    YPredicted = string(YPredicted);
    % figure('Name','Matriz de Confusión para LS-WSVM Funcional','NumberTitle','off');
    % cm=confusionchart(YTest, YPredicted);
    % cm.RowSummary = 'row-normalized';
    % cm.ColumnSummary = 'column-normalized';
    % drawnow;
end

