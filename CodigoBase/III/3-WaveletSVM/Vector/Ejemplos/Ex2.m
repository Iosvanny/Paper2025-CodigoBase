% LS_WSVM_Example_Complex_Modified.m
% Prueba del algoritmo LS-WSVM multiclase con datos no lineales (formato tipo TF-IDF)

%% 1. Generar datos de 4 clases con distribuciones distintas
rng(2);  % reproducibilidad
N = 60;  % muestras por clase

theta1 = linspace(0, 2*pi, N)';                  
X1 = [cos(theta1), sin(theta1)] + 0.1*randn(N,2);  % Clase 1: círculo pequeño

theta2 = linspace(0, 2*pi, N)';
X2 = 2 * [cos(theta2), sin(theta2)] + 0.2*randn(N,2);  % Clase 2: círculo medio

X3 = randn(N,2) + [3 3];     % Clase 3: gaussiana desplazada
X4 = randn(N,2) + [-3 -3];   % Clase 4: gaussiana opuesta

X = [X1; X2; X3; X4];
Y = [ones(N,1); 2*ones(N,1); 3*ones(N,1); 4*ones(N,1)];

% Mezclar aleatoriamente
perm = randperm(length(Y));
X = X(perm,:);
Y = Y(perm);

%% 2. Separar entrenamiento / prueba (70/30)
cv = cvpartition(Y, 'HoldOut', 0.3);
Xtrain = X(training(cv), :);  % [Ntrain x d]
Ytrain = Y(training(cv));
Xtest  = X(test(cv), :);      % [Ntest x d]
Ytest  = Y(test(cv));

% Convertir a formato tipo TF-IDF [features x samples]
TFIDF_train = Xtrain';  % [d x Ntrain]
TFIDF_test  = Xtest';   % [d x Ntest]

%% 3. Parámetros del LS-WSVM
wavelet_type = 'mexican_hat';  % 'morlet' o 'mexican_hat'
num_classes = 4;
sigma = 1.0;     % más fino para bordes curvos
gamma = 1.0;

%% 4. Clasificación con la nueva función
Ypred = LS_WSVM_multiclase(TFIDF_train, Ytrain, TFIDF_test, wavelet_type, num_classes, sigma, gamma);

%% 5. Evaluación
accuracy = mean(Ypred == Ytest);
fprintf('\nPrecisión LS-WSVM (4 clases no lineales): %.2f%%\n', accuracy * 100);

%% 6. Visualización con t-SNE
Xtotal = [Xtrain; Xtest];
Yreal = [Ytrain; Ytest];
Ypred_all = [Ytrain; Ypred];

tsne_coords = tsne(Xtotal, 'NumDimensions', 2, 'Perplexity', 20);

% Separar para graficar
n_train = size(Xtrain,1);
tsne_train = tsne_coords(1:n_train,:);
tsne_test  = tsne_coords(n_train+1:end,:);

figure;
gscatter(tsne_train(:,1), tsne_train(:,2), Ytrain, lines(num_classes), 'o', 8, 'filled');
hold on;
gscatter(tsne_test(:,1), tsne_test(:,2), Ypred, lines(num_classes), 'x', 10);
legend('Clase 1 (train)', 'Clase 2', 'Clase 3', 'Clase 4', ...
       'Pred 1', 'Pred 2', 'Pred 3', 'Pred 4');
title('Clasificación LS-WSVM - t-SNE (Ejemplo complejo)');
grid on;
