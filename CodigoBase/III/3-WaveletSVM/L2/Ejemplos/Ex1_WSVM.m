% Documentos como funciones
datetime

docs = {
    @(x) sin(2*pi*x), @(x) sin(2*pi*x + pi/6), @(x) cos(2*pi*x), ...
    @(x) exp(-x), @(x) exp(-2*x), @(x) exp(-x + 0.1), ...
    @(x) x.^2, @(x) x.^2 + 0.1, @(x) log(x + 1), @(x) log(x + 1.1)
};
labels = [1 1 1 2 2 2 3 3 3 3];

% Ejecutar el método LS-WSVM funcional
[XTest, YTest, YPredicted] = LS_WSVM_functional( ...
    docs, labels, ...
    70, ...            % % de prueba
    'mexican_hat', ... % tipo de wavelet
    3, ...             % número de clases
    1, ...             % sigma
    0.1,100);              % gamma
