function comparar_clasificacion(M, true_labels, predicted_labels, informacion,varargin)
    % Esta función crea una representación visual usando t-SNE (también se puede usar PCA) del agrupamiento vs la clasificación real 

    %INPUT
    %.M = matriz TF-IDF (documentos en columnas)
    %.true_labels, predicted_labels: vectores de etiquetas
    % Opciones:
    %   'Dim'    : 2 o 3
    %   'Method' : 'tsne' o 'pca' 

    %Parse parámetros opcionales
    p = inputParser;
    addParameter(p, 'Dim', 2, @(x) ismember(x, [2 3]));
    addParameter(p, 'Method', 'tsne', @(x) ismember(lower(x), {'tsne', 'pca'}));
    parse(p, varargin{:});
    dim = p.Results.Dim;
    method = lower(p.Results.Method);

    % --- Preparar datos ---
    if issparse(M)
        M = full(M);
    end
    M = M';  % Documentos en filas
    true_labels = categorical(true_labels(:));
    predicted_labels = categorical(predicted_labels(:));

    %Forzar mismo conjunto de categorías y orden ---
    all_labels = union(categories(true_labels), categories(predicted_labels));
    true_labels = categorical(true_labels, all_labels, 'Ordinal', true);
    predicted_labels = categorical(predicted_labels, all_labels, 'Ordinal', true);

    %Normalizar para distancia
    M_norm = normalize(M, 2, 'norm');
    M_norm(isnan(M_norm)) = 0;

    %Eliminar documentos inválidos
    idx_nan = any(isnan(M_norm), 2);
    if any(idx_nan)
        warning('Se eliminaron %d documentos con NaN.', sum(idx_nan));
        M_norm(idx_nan, :) = [];
        true_labels(idx_nan) = [];
        predicted_labels(idx_nan) = [];
    end

    % Reducción de dimensión
    switch method
        case 'tsne'
            disp('Ejecutando t-SNE...');
            Y = tsne(M_norm, 'Distance', 'euclidean', 'NumDimensions', dim);
        case 'pca'
            disp('Ejecutando PCA...');
            [~, Y_all] = pca(M_norm);
            Y = Y_all(:, 1:dim);
    end

    %Visualización
    nombre_tsne=string('t-SNE: ')+string(dim)+string("-")+string(informacion)
    figure('Name',nombre_tsne,'NumberTitle','on');

    if dim == 2
        subplot(1,2,1);
        gscatter(Y(:,1), Y(:,2), true_labels);
        title('Etiquetas Reales');
        xlabel('Dim 1'); ylabel('Dim 2'); grid on;

        subplot(1,2,2);
        gscatter(Y(:,1), Y(:,2), predicted_labels);
        title('Etiquetas Predichas');
        xlabel('Dim 1'); ylabel('Dim 2'); grid on;

    elseif dim == 3
        subplot(1,2,1);
        hold on;
        categs = categories(true_labels);
        colors = lines(numel(categs));
        for i = 1:numel(categs)
            idx = true_labels == categs{i};
            scatter3(Y(idx,1), Y(idx,2), Y(idx,3), 36, colors(i,:), 'filled');
        end
        title('Etiquetas Reales (3D)');
        xlabel('Dim 1'); ylabel('Dim 2'); zlabel('Dim 3'); grid on; view(3);
        legend(categs, 'Location', 'eastoutside');
        hold off;
        
        subplot(1,2,2);
        hold on;
        for i = 1:numel(categs)
            idx = predicted_labels == categs{i};
            scatter3(Y(idx,1), Y(idx,2), Y(idx,3), 36, colors(i,:), 'filled');
        end
        title('Etiquetas Predichas (3D)');
        xlabel('Dim 1'); ylabel('Dim 2'); zlabel('Dim 3'); grid on; view(3);
        legend(categs, 'Location', 'eastoutside');
        hold off;

    end
end
