function [XTest, YTest, YPredicted,Accuracy,tiempo] = knn_funcional(M, Labels, c, k, percent_test,m)
    %Esta funcion aplica el método KNN a un conjunto de funciones sobre el intervalo [1,m] (usa L2 como métrica fija)

    %INPUT
    %.M = cell array de funciones (documentos)
    %.Labels = vector de etiquetas
    %.c = número de clases
    %.k = número de vecinos
    %.percent_test: porcentaje para test
    %.m = # de términos (cantidad de filas)

    tic;
    fprintf('Algoritmo KNN Funcional iniciado...\n');

    [clases,~,numeric_labels]=unique(Labels);

    rng(0); % Para reproducibilidad
    cv = cvpartition(numeric_labels, "HoldOut", percent_test/100);

    train_idx = training(cv);
    test_idx = test(cv);

    train_docs = M(train_idx);
    train_labels = numeric_labels(train_idx);
    test_docs = M(test_idx);
    YTest = numeric_labels(test_idx);

    % Chequear si hay clases ausentes
    uniqueTrainClasses = unique(train_labels);
    if numel(uniqueTrainClasses) < c
        warning('Solo %d de %d clases están presentes en el conjunto de entrenamiento.', ...
            numel(uniqueTrainClasses), c);
    end

    % Clasificar cada documento de prueba
    num_test = numel(test_docs);
    YPredicted = strings(num_test,1);

    for i = 1:num_test
        YPredicted(i) = knn_l2(test_docs{i}, train_docs, train_labels, k, 1, m);
    end
    YPredicted=str2double(YPredicted);

    YTestA=string(YTest);
    YPredictedA=string(YPredicted);

    Accuracy = sum(YPredictedA' == YTestA) / num_test * 100;
    % fprintf('Precisión: %.2f%%\n', Accuracy);

    tiempo = toc;
    fprintf('Tiempo de ejecución: %.4f segundos\n', tiempo);

    YTest=clases(YTest);
    YPredicted=clases(YPredicted);

    % %Matriz de confusión
    % figure('Name','Matriz de Confusión para KNN Funcional','NumberTitle','off');
    % cm=confusionchart(YTest, YPredicted);
    % cm.RowSummary = 'row-normalized';
    % cm.ColumnSummary = 'column-normalized';
    % drawnow;

    % También devolvemos los documentos de prueba (funciones)
    XTest = test_docs;
    XTest=Func_to_Matrix(XTest,m);
end

% function [XTest, YTest, YPredicted, Accuracy, tiempo] = knn_funcional(M, Labels, c, k, percent_test, m)
%     %Esta funcion aplica el método KNN a un conjunto de funciones sobre el intervalo [1,m] (usa L2 como métrica fija)
%     %Soporte en GPU
% 
%     %INPUT
%     %.M = cell array de funciones (documentos)
%     %.Labels = vector de etiquetas
%     %.c = número de clases
%     %.k = número de vecinos
%     %.percent_test: porcentaje para test
%     %.m = # de términos (cantidad de filas)
% 
%     tic;
%     fprintf('Algoritmo KNN Funcional (GPU) iniciado...\n');
% 
%     % Mapear etiquetas a índices numéricos
%     [clases, ~, numeric_labels] = unique(Labels);
% 
%     rng(0); % Para reproducibilidad
%     cv = cvpartition(numeric_labels, "HoldOut", percent_test / 100);
% 
%     train_idx = training(cv);
%     test_idx = test(cv);
% 
%     train_docs = M(train_idx);
%     train_labels = numeric_labels(train_idx);
%     test_docs = M(test_idx);
%     YTest = numeric_labels(test_idx);
% 
%     % Validación de cobertura de clases
%     if numel(unique(train_labels)) < c
%         warning('Solo %d de %d clases están presentes en el conjunto de entrenamiento.', ...
%             numel(unique(train_labels)), c);
%     end
% 
%     % Convertir funciones a matrices para GPU
%     train_mat = Func_to_Matrix(train_docs, m);  % m x n_train
%     test_mat = Func_to_Matrix(test_docs, m);    % m x n_test
% 
%     use_gpu = gpuDeviceCount > 0;
%     if use_gpu
%         train_mat = gpuArray(train_mat);
%         test_mat = gpuArray(test_mat);
%     end
% 
%     % Clasificación KNN usando distancia L2 en GPU
%     n_test = size(test_mat, 2);
%     YPredicted = zeros(n_test, 1, 'like', train_labels);
% 
%     for i = 1:n_test
%         x = test_mat(:, i);
%         dists = sqrt(sum((train_mat - x).^2, 1));
%         [~, idx] = mink(dists, k);
%         nearest_labels = train_labels(idx);
%         YPredicted(i) = mode(gather(nearest_labels));  % traer a CPU para mode
%     end
% 
%     % Evaluación
%     Accuracy = sum(YPredicted == YTest) / n_test * 100;
% 
%     % Salidas
%     tiempo = toc;
%     fprintf('Tiempo de ejecución: %.4f segundos\n', tiempo);
% 
%     % Convertir a etiquetas originales (strings)
%     YTest = clases(YTest);
%     YPredicted = clases(YPredicted);
% 
%     % Matriz de confusión
%     figure('Name', 'Matriz de Confusión para KNN Funcional (GPU)', 'NumberTitle', 'off');
%     cm = confusionchart(YTest, YPredicted);
%     cm.RowSummary = 'row-normalized';
%     cm.ColumnSummary = 'column-normalized';
%     drawnow;
% 
%     % Salida XTest como matriz de funciones en CPU
%     XTest = Func_to_Matrix(test_docs, m);  % m x n_test en CPU
% end
