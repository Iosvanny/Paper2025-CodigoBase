clc; clear; close all;

% 🔹 Simulación de datos: Matriz TF-IDF (términos x documentos)
num_terms = 100;  % Cantidad de términos
num_docs_train = 80;  % Documentos de entrenamiento
num_docs_test = 20;  % Documentos de prueba

rng(42);  % Fijar semilla para reproducibilidad
X_train = abs(randn(num_terms, num_docs_train));  % Matriz TF-IDF simulada

% 🔹 Generar etiquetas de clases (5 clases: 1, 2, 3, 4 y 5)
num_classes = 5;
y_train = repelem(1:num_classes, num_docs_train / num_classes)  % 16 documentos por clase

% 🔹 Simulación de documentos de prueba
X_test = abs(randn(num_terms, num_docs_test));  % TF-IDF de prueba

% 🔹 Definir número de vecinos para KNN
k = 5;

% 🔹 Seleccionar clases específicas para la clasificación (ejemplo: solo 4 clases)
allowed_classes = [1, 2, 3, 4];

% 🔹 Ejecutar KNN con selección de clases
predicted_labels = KNN_classifier(X_train, y_train, X_test, k, allowed_classes, 'cosine');