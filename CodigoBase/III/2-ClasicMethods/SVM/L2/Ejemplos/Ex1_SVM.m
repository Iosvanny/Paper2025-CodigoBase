%--------------------------SVM------------------------------
datetime

% === Datos de entrenamiento ===
train_docs = {
    @(x) sin(2*pi*x), 
    @(x) sin(2*pi*x + pi/6), 
    @(x) cos(2*pi*x),
    @(x) exp(-x), 
    @(x) x.^2, 
    @(x) log(x + 1)
};
train_labels = [1, 1, 1, 2, 3, 3];  % 3 clases

% === Datos de prueba ===
test_docs = {
    @(x) sin(2*pi*x + pi/12),   % cercano a clase 1
    @(x) exp(-2*x),             % cercano a clase 2
    @(x) x.^2 + 0.1,            % cercano a clase 3
    @(x) cos(2*pi*x + pi/8),    % clase 1
    @(x) log(x + 1.1),          % clase 3
    @(x) exp(-x + 0.1)          % clase 2
};
true_labels = [1, 2, 3, 1, 3, 2];  % etiquetas reales

% Parámetros del clasificador
% k = 1;
% a = 0;
% b = 1;

% Clasificación de todas las funciones de prueba
n_test = numel(test_docs);
predicted_labels = zeros(n_test, 1);

% === Unir documentos y etiquetas ===
all_docs = [train_docs, test_docs];           % Cell array de todas las funciones
all_labels = [train_labels, true_labels];     % Etiquetas correspondientes

% Convertir a tipo string para compatibilidad con strcmp y SVM
all_labels = string(all_labels);

% Número de clases
c = numel(unique(all_labels));

% Definir porcentaje de test según el conjunto actual (mitad test)
percent_test = 48;

% Ejecutar el método SVM funcional

[XTest, YTest, YPredicted] = svm_mc_functional(all_docs, all_labels, 3, percent_test, 'linear', 100);

% === Calcular precisión y matriz de confusión ===
acc = sum(YPredicted' == YTest) / numel(YTest);
fprintf('Precisión (SVM funcional): %.2f%%\n', acc * 100);

% Matriz de confusión (adicional, por si quieres manipularla fuera de la función)
conf_mat = confusionmat(YTest, YPredicted);
disp('Matriz de confusión (SVM funcional):');
disp(conf_mat);
