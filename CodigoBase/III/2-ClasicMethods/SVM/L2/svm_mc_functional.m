function [XTest, YTest, YPredicted, Accuracy, tiempo] = svm_mc_functional(Funcs, Labels, c, percent_test, kernel, m)
    % SVM multiclase usando funciones evaluadas (Optimizado GPU + Parallel Pool)
    % Mantiene las mismas entradas que la versión original
    
    tic;
    fprintf('Algoritmo SVM Multiclase (GPU + Parallel Pool)\n');

    Labels = string(Labels);
    nFuncs = numel(Funcs);

    % --- Dominio de evaluación
    x_eval = linspace(1, m, m);

    % --- Extraer base spline desde Funcs{1}
    f_meta = functions(Funcs{1});
    workspace_data = f_meta.workspace{1};
    B_spline = workspace_data.B_spline;  % Base spline común
    
    % --- Extraer coeficientes de todas las funciones
    fprintf('Extrayendo coeficientes...\n');
    nBases = length(workspace_data.coeficientes);
    coef_matrix = zeros(nBases, nFuncs, 'gpuArray'); % GPU para multiplicación
    for i = 1:nFuncs
        f_meta = functions(Funcs{i});
        workspace_data = f_meta.workspace{1};
        coef_matrix(:,i) = gpuArray(workspace_data.coeficientes);
    end

    % --- Evaluar base spline una sola vez en CPU
    fprintf('Evaluando base spline...\n');
    Bvals_cpu = fnval(B_spline, x_eval);  % (#bases × m)

    % --- Mover base spline a GPU
    Bvals_gpu = gpuArray(Bvals_cpu);

    % --- Calcular matriz M (documentos × puntos) en GPU
    fprintf('Construyendo matriz M en GPU...\n');
    M_gpu = (coef_matrix' * Bvals_gpu);  % nFuncs × m
    M_gpu = normalize(M_gpu, 2);

    % --- Pasar M a CPU para SVM
    M = gather(M_gpu);

    % --- División entrenamiento/prueba
    rng(0);
    cv = cvpartition(Labels, 'HoldOut', percent_test / 100, 'Stratify', true);
    XTrain = M(training(cv), :);
    YTrain = Labels(training(cv));
    XTest  = M(test(cv), :);
    YTest  = Labels(test(cv));

    if numel(unique(YTrain)) < c
        warning('Solo %d de %d clases presentes en entrenamiento.', numel(unique(YTrain)), c);
    end

    % --- Entrenamiento SVM en CPU con Parallel Pool
    pool = gcp('nocreate');
    if isempty(pool)
        parpool; % iniciar pool si no está activo
    end

    fprintf('Entrenando SVM en CPU (Parallel Pool)...\n');
    template = templateSVM('KernelFunction', kernel, ...
                           'KernelScale', 'auto', ...
                           'Standardize', false);
    opts = statset('UseParallel', true);

    SVMModel = fitcecoc(XTrain, YTrain, ...
        'Learners', template, ...
        'Coding', 'onevsall', ...
        'ObservationsIn', 'rows', ...
        'Options', opts);

    % --- Predicción
    fprintf('Prediciendo...\n');
    YPredicted = predict(SVMModel, XTest);
    YPredicted = string(YPredicted);

    % --- Métricas
    Accuracy = sum(YPredicted' == YTest) / numel(YTest) * 100;
    tiempo = toc;

    % fprintf('✅ Precisión: %.2f%% | Tiempo total: %.2f seg\n', Accuracy, tiempo);
end