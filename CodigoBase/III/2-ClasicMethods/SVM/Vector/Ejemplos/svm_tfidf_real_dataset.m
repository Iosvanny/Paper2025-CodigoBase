function svm_tfidf_real_dataset()
    % svm_tfidf_real_dataset: Entrena un modelo SVM con datos reales de SMS (ham/spam)

    % ------------------------------
    % 1. Descargar dataset si no existe
    % ------------------------------
    filename = 'SMSSpamCollection.tsv';
    if ~isfile(filename)
        url = 'https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv';
        fprintf('Descargando dataset desde:\n%s\n', url);
        websave(filename, url);
    end

    % ------------------------------
    % 2. Cargar datos
    % ------------------------------
    data = readtable(filename, 'Delimiter', '\t', 'ReadVariableNames', false);
    labels_raw = data.Var1;    % 'ham' o 'spam'
    texts_raw = data.Var2;     % mensajes

    labels = strcmp(labels_raw, 'spam');  % spam = 1, ham = 0

    % ------------------------------
    % 3. Preprocesamiento
    % ------------------------------
    fprintf('Preprocesando %d mensajes...\n', numel(texts_raw));
    docs = tokenizedDocument(texts_raw);
    docs = lower(docs);
    docs = erasePunctuation(docs);
    docs = removeStopWords(docs);

    % ------------------------------
    % 4. Vectorización TF-IDF
    % ------------------------------
    bag = bagOfWords(docs);
    bag = removeInfrequentWords(bag, 2);  % opcional
    X = full(tfidf(bag));  % convertir a matriz densa

    % ------------------------------
    % 5. Separar en entrenamiento y prueba
    % ------------------------------
    rng(1);  % para reproducibilidad
    cv = cvpartition(labels, 'HoldOut', 0.3);

    X_train = X(training(cv), :);
    X_test  = X(test(cv), :);
    y_train = labels(training(cv));
    y_test  = labels(test(cv));

    % ------------------------------
    % 6. Entrenar modelo SVM
    % ------------------------------
    kernel = 'linear';
    SVMModel = fitcecoc(X_train, y_train, 'Learners', templateSVM('KernelFunction', kernel));

    % ------------------------------
    % 7. Predecir y evaluar
    % ------------------------------
    predicted = predict(SVMModel, X_test);

    accuracy = mean(predicted == y_test);
    fprintf('Precisión del modelo SVM: %.2f%%\n', accuracy * 100);

    % ------------------------------
    % 8. Visualizar matriz de confusión
    % ------------------------------
    figure;
    confusionchart(y_test, predicted, ...
        'RowSummary','row-normalized', ...
        'ColumnSummary','column-normalized', ...
        'Title', 'Matriz de Confusión - SMS Spam');

    % ------------------------------
    % 9. Reporte rápido
    % ------------------------------
    fprintf('Mensajes de prueba: %d\n', numel(y_test));
    fprintf('Correctos: %d\n', sum(predicted == y_test));
    fprintf('Incorrectos: %d\n', sum(predicted ~= y_test));
end
