% LS_WSVM_Example_Modified.m
% Clasificación multiclase con LS-WSVM y datos sintéticos en formato tipo TF-IDF

%% 1. Generar datos sintéticos
rng(1);  % reproducibilidad
N = 50;  % puntos por clase

X1 = randn(N, 2) + [2, 2];
X2 = randn(N, 2) + [-2, 2];
X3 = randn(N, 2) + [0, -2];

X = [X1; X2; X3];
Y = [ones(N,1); 2*ones(N,1); 3*ones(N,1)];

% Mezclar
perm = randperm(length(Y));
X = X(perm, :);
Y = Y(perm);

% Separar train / test
cv = cvpartition(Y, 'HoldOut', 0.3);
Xtrain = X(training(cv), :);  % [Ntrain x d]
Ytrain = Y(training(cv));
Xtest  = X(test(cv), :);      % [Ntest x d]
Ytest  = Y(test(cv));

% Convertir al formato tipo TF-IDF [features x samples]
TFIDF_train = Xtrain';  % [d x Ntrain]
TFIDF_test  = Xtest';   % [d x Ntest]

%% 2. Parámetros de LS-WSVM
wavelet_type = 'morlet';  % 'morlet' o 'mexican_hat'
num_classes = 3;
sigma = 1.5;
gamma = 1.0;

%% 3. Entrenamiento y predicción con función modificada
Ypred = LS_WSVM_multiclase(TFIDF_train, Ytrain, TFIDF_test, wavelet_type, num_classes, sigma, gamma);

%% 4. Evaluación
accuracy = mean(Ypred == Ytest);
fprintf('Precisión LS-WSVM: %.2f%%\n', accuracy * 100);

%% 5. Visualización con t-SNE
X_all = [Xtrain; Xtest];
labels_all = [Ytrain; Ypred];
Ytrue_all = [Ytrain; Ytest];
tsne_data = tsne(X_all, 'NumDimensions', 2);

% Dividir
n_train = size(Xtrain,1);
tsne_train = tsne_data(1:n_train,:);
tsne_test  = tsne_data(n_train+1:end,:);

% Graficar
figure;
gscatter(tsne_train(:,1), tsne_train(:,2), Ytrain, lines(num_classes), 'o', 8, 'filled');
hold on;
gscatter(tsne_test(:,1), tsne_test(:,2), Ypred, lines(num_classes), 'x', 10);
legend('Clase 1 (train)', 'Clase 2', 'Clase 3', 'Pred Clase 1', 'Pred Clase 2', 'Pred Clase 3');
title('t-SNE - LS-WSVM Clasificación');
grid on;
