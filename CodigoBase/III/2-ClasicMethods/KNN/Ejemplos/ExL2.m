clc;
clear;

datetime

% === Todos los documentos (entrenamiento + prueba juntos) ===
all_docs = {
    @(x) sin(2*pi*x), 
    @(x) sin(2*pi*x + pi/6), 
    @(x) cos(2*pi*x),
    @(x) exp(-x), 
    @(x) x.^2, 
    @(x) log(x + 1),
    @(x) sin(2*pi*x + pi/12),    % prueba
    @(x) exp(-2*x),              % prueba
    @(x) x.^2 + 0.1,             % prueba
    @(x) cos(2*pi*x + pi/8),     % prueba
    @(x) log(x + 1.1),           % prueba
    @(x) exp(-x + 0.1)           % prueba
};

% Etiquetas correspondientes
all_labels = [1, 1, 1, 2, 3, 3, 1, 2, 3, 1, 3, 2];  % 3 clases

% === Parámetros ===
k = 1;
percent_test = 80;  % por ejemplo, 50% para test
c = 3;              % número de clases

% === Clasificación con KNN funcional ===
[XTest, YTest, YPredicted] = eval_knn(all_docs, all_labels, c, k, percent_test,'metric',100);

% === Mostrar matriz de confusión ===
fprintf('\nEtiquetas verdaderas: \n'); disp(YTest);
fprintf('Etiquetas predichas: \n'); disp(YPredicted');

% === Opcional: probar varios valores de k ===
% ks = 1:5;
% for k = ks
%     fprintf('\n--- Probando con k = %d ---\n', k);
%     [~, YTest_k, YPred_k] = knn_funcional(all_docs, all_labels, c, k, percent_test);
%     acc_k = sum(YPred_k' == string(YTest_k)) / numel(YTest_k);
%     fprintf('Precisión con k = %d: %.2f%%\n', k, acc_k * 100);
% end
