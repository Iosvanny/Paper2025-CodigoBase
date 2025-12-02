clc; clear;

%----------------------------------------------
%         PRUEBA SVM FUNCIONAL CONJUNTO GRANDE
%----------------------------------------------
fprintf('\n=== Prueba SVM Multiclase con funciones ===\n');

% Semilla para reproducibilidad
rng(1);

% Número de funciones por clase
n_per_class = 10;

% === Clase 1: funciones oscilatorias (tipo seno/coseno) ===
class1 = arrayfun(@(i) @(x) sin(2*pi*x + rand()*pi/4), 1:n_per_class, 'UniformOutput', false);

% === Clase 2: funciones exponenciales decrecientes ===
class2 = arrayfun(@(i) @(x) exp(-(x + rand()*0.5)), 1:n_per_class, 'UniformOutput', false);

% === Clase 3: funciones cuadráticas desplazadas ===
class3 = arrayfun(@(i) @(x) (x + rand()*0.3).^2, 1:n_per_class, 'UniformOutput', false);

% Unir todas las funciones y etiquetas
all_funcs = [class1, class2, class3];
all_labels = [repmat(1,1,n_per_class), repmat(2,1,n_per_class), repmat(3,1,n_per_class)];

% Número total de clases
c = numel(unique(all_labels));

% Parámetros del clasificador
percent_test = 40;
kernel = 'rbf';      % o 'linear'
m = 100;             % número de puntos de evaluación

% === Ejecutar SVM funcional ===
[XTest, YTest, YPredicted] = svm_mc_functional(all_funcs, all_labels, c, percent_test, kernel, m);

% === Comparación de predicciones ===
% T = table(YTest(:), YPredicted(:), 'VariableNames', {'Real', 'Predicho'});
% disp(T);

% === Precisión general (también se muestra dentro de la función) ===
acc = sum(YPredicted' == YTest) / numel(YTest);
fprintf('\nPrecisión final: %.2f%%\n', acc * 100);
