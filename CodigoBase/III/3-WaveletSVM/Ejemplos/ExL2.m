%Probando el metodo LS-WSVM junto a Modelo_L2 (representa la TFIDF como funciones de L2)

% % Datos sintéticos con estructura
% A = [...
%     repmat(sin((1:20)' / 4), 1, 4), ...
%     repmat(exp(-(1:20)' / 6), 1, 4), ...
%     repmat(log((1:20)' + 1), 1, 4)];
% labels = [1 1 1 1 2 2 2 2 3 3 3 3];
% [m, n] = size(A);
% 
% %% Base B-spline
% orden = 3;
% tipo = 'uniforme';
% B_spline = BSpline(A, orden, tipo);
% 
% %% Convertir a funciones L2
% Funcs = Modelo_L2(A, B_spline);
% 
% %% Aplicar LS-WSVM funcional
% percent_test = 80;
% wavelet_type = 'mexican_hat';  % o 'morlet'
% sigma = 1;
% gamma = 0.5;
% 
% [XTest, YTest, YPredicted] = LS_WSVM_functional(Funcs, labels, ...
%     percent_test, wavelet_type, 3, sigma, gamma, m);

%EXAMPLE 2

%% 1. Datos sintéticos estructurados y variados
rng(1);  % Semilla reproducible
m = 30;  % Número de términos / puntos base
n_per_class = 4;  % Documentos por clase

% Clase 1: senoidales con variaciones de fase
C1 = arrayfun(@(i) sin((1:m)'/4 + rand*0.5) + 0.05*randn(m,1), 1:n_per_class, 'UniformOutput', false);
% Clase 2: funciones cuadráticas con ruido
C2 = arrayfun(@(i) ((1:m)'/m).^2 + 0.1*randn(m,1), 1:n_per_class, 'UniformOutput', false);
% Clase 3: funciones exponenciales decrecientes
C3 = arrayfun(@(i) exp(-(1:m)'/rand*4) + 0.02*randn(m,1), 1:n_per_class, 'UniformOutput', false);

% Unir todas en una matriz
A = horzcat(C1{:}, C2{:}, C3{:});
A = max(A, 0);  % eliminar valores negativos por ruido

% Etiquetas
labels = [1*ones(1, n_per_class), 2*ones(1, n_per_class), 3*ones(1, n_per_class)];

%% 2. Generar base B-spline
orden = 3;
tipo = 'abierto';
B_spline = BSpline(A, orden, tipo);

%% 3. Convertir a funciones L2
Funcs = Modelo_L2(A, B_spline);

%% 4. Aplicar LS-WSVM funcional
percent_test = 80;
wavelet_type = 'mexican_hat';  % o 'mexican_hat', 'db3', etc.
sigma = 3;
gamma = 1;

[XTest, YTest, YPredicted] = eval_lswsvm(Funcs, labels, ...
    percent_test, wavelet_type, 3, sigma, gamma, m);


%Example 3
%% 1. Crear datos estructurados
% rng(42);  % Semilla reproducible
% m = 500;  % Términos
% docs_per_class = 5;
% n = docs_per_class * 4;  % Total de documentos
% 
% % Base de puntos
% x = linspace(1, m, m)';
% 
% % Clase 1: Senoidales oscilantes
% C1 = arrayfun(@(i) sin(2*pi*x/m + rand()*0.5) + 0.05*randn(m,1), 1:docs_per_class, 'UniformOutput', false);
% % Clase 2: Exponenciales decrecientes
% C2 = arrayfun(@(i) exp(-x/(rand()*150 + 50)) + 0.05*randn(m,1), 1:docs_per_class, 'UniformOutput', false);
% % Clase 3: Cuadráticas normalizadas
% C3 = arrayfun(@(i) ((x/m) + rand*0.2).^2 + 0.02*randn(m,1), 1:docs_per_class, 'UniformOutput', false);
% % Clase 4: Logarítmicas
% C4 = arrayfun(@(i) log(x + rand()*5 + 1) + 0.05*randn(m,1), 1:docs_per_class, 'UniformOutput', false);
% 
% % Unir todos los documentos en una matriz A
% A = horzcat(C1{:}, C2{:}, C3{:}, C4{:});
% A = max(A, 0);  % Clipping por ruido negativo
% 
% % Etiquetas
% labels = [1*ones(1, docs_per_class), ...
%           2*ones(1, docs_per_class), ...
%           3*ones(1, docs_per_class), ...
%           4*ones(1, docs_per_class)];
% 
% %% 2. Crear base B-spline
% orden = 4;
% tipo = 'uniforme';
% B_spline = BSpline(A, orden, tipo);  % Usará [1, m] como dominio
% 
% %% 3. Construir funciones en L²
% Funcs = Modelo_L2(A, B_spline);
% 
% %% 4. Clasificación LS-WSVM funcional
% percent_test = 50
% wavelet_type = 'mexican_hat'  % O 'morlet', 'db3', etc.
% sigma = 2;
% gamma = 1;
% 
% [XTest, YTest, YPredicted] = LS_WSVM_functional(Funcs, labels, ...
%     percent_test, wavelet_type, 4, sigma, gamma, m);
