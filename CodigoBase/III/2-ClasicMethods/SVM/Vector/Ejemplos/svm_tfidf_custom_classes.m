function predicted_labels = svm_tfidf_custom_classes(X_train, y_train, X_test, allowed_classes, kernel)
    % Entrena un SVM multiclase con visualización t-SNE
    if nargin < 5
        kernel = 'linear';
    end

    % 🔹 Verificar tamaños antes de filtrar
    fprintf('X_train: %d términos x %d documentos\n', size(X_train,1), size(X_train,2));
    fprintf('y_train: %d etiquetas\n', numel(y_train));

    if size(X_train, 2) ~= numel(y_train)
        error('Incompatibilidad: X_train tiene %d columnas pero y_train tiene %d etiquetas.', size(X_train,2), numel(y_train));
    end

    % 🔹 Filtrar por clases permitidas
    indices_validos = ismember(y_train, allowed_classes);
    X_train = X_train(:, indices_validos);
    y_train = y_train(indices_validos);

    % 🔹 Transponer para SVM
    X_train = X_train';
    X_test = X_test';

    % 🔹 Entrenar SVM multiclase
    SVMTemplate = templateSVM('KernelFunction', kernel);
    SVMModel = fitcecoc(X_train, y_train, 'Coding', 'onevsone', 'Learners', SVMTemplate);

    % 🔹 Predecir
    predicted_labels = predict(SVMModel, X_test);

    % 🔹 Visualización t-SNE
    all_data = [X_train; X_test];
    tsne_results = tsne(all_data, 'NumDimensions', 2, 'Perplexity', 5, 'Standardize', true);

    train_2D = tsne_results(1:size(X_train,1), :);
    test_2D = tsne_results(size(X_train,1)+1:end, :);

    % 🔹 Plot
    figure;
    hold on;
    colors = lines(numel(allowed_classes));
    gscatter(train_2D(:,1), train_2D(:,2), y_train, colors, 'o', 8, 'filled');
    gscatter(test_2D(:,1), test_2D(:,2), predicted_labels, colors, 'x', 10, 'filled');

    for i = 1:size(X_test,1)
        text(test_2D(i,1), test_2D(i,2), sprintf('D%d', i), ...
            'VerticalAlignment', 'bottom', 'HorizontalAlignment', 'right', ...
            'FontSize', 8, 'FontWeight', 'bold', 'Color', 'k');
    end

    xlabel('t-SNE Dim 1');
    ylabel('t-SNE Dim 2');
    title(['SVM Multiclase con Kernel ', kernel]);
    legend(arrayfun(@(x) sprintf('Clase %d', x), allowed_classes, 'UniformOutput', false), 'Location', 'best');
    grid on;
    hold off;

    % 🔹 Imprimir resultados
    disp('Etiquetas predichas:');
    disp(predicted_labels);
end
