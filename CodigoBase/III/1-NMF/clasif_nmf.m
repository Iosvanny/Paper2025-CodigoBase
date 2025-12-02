function [XTest, YTest, cluster_termN, cluster_docN, YPredictedN, Accuracy, tiempo] = clasif_nmf(M, W, H, bow, true_labels, wordclouds, tablas, informacion)
    % CLASIF_NMF optimizada para GPU + Parallel Pool, salidas en CPU
    % Entrada y salida idénticas a la original, salidas siempre CPU

    tic;
    fprintf('Clasificación NMF optimizada (GPU + Parallel Pool)...\n');

    % --- Asegurar GPU ---
    use_gpu = gpuDeviceCount > 0;
    if use_gpu
        fprintf('GPU detectada: %s\n', gpuDevice().Name);
        M_gpu = gpuArray(M);
        W_gpu = gpuArray(W);
        H_gpu = gpuArray(H);
    else
        M_gpu = M;
        W_gpu = W;
        H_gpu = H;
    end

    % --- Asignar datos de prueba ---
    XTest = M; % salida debe estar en CPU
    YTest = true_labels;
    nombre_clases = unique(YTest);

    % --- Clustering en GPU ---
    [cluster_term, cluster_doc] = clusterNMF(W_gpu, H_gpu);

    % --- Predicción documentos ---
    YPredicted = make_YPred_from_agrup(cluster_doc);
    [Accuracy_val, YPredictedN_val, YPredictedN_idx] = accuracy_func(true_labels, YPredicted, 'no'); 
    cluster_docN_val = make_agrup_from_YPred(YPredictedN_val);

    % --- Predicción términos ---
    YPredicted_words = make_YPred_from_agrup(cluster_term);
    YPredicted_wordsN_idx = aplicar_munkres_a_terminos(YPredicted_words, YPredicted, YPredictedN_idx);
    cluster_termN_val = make_agrup_from_YPred(YPredicted_wordsN_idx);

    % --- Verificar consistencia ---
    if numel(unique(YPredicted_words)) == numel(unique(YPredicted)) && ...
       all(unique(YPredicted_words) == unique(YPredicted))

        % --- Pesos términos (GPU) ---
        pesos_term = pesosNMF(W_gpu, cluster_termN_val);

        % --- Wordclouds y tablas ---
        if strcmp(wordclouds, 'si') || strcmp(tablas, 'si')
            v = bow.Vocabulary; % Vocabulario del BoW
            
            % Usar Parallel Pool si hay muchos clusters
            poolobj = gcp('nocreate');
            if isempty(poolobj)
                parpool; 
            end

            if strcmp(wordclouds, 'si')
                fprintf('Generando Wordclouds...\n');
            end
            if strcmp(tablas, 'si')
                fprintf('Generando tablas de clusters...\n');
            end

            % Ejecutar wordc (cálculo GPU, gráficos CPU)
            wordc(v, cluster_termN_val, pesos_term, nombre_clases, wordclouds, tablas, informacion);

            % Ejecutar docc (ligero)
            if strcmp(tablas, 'si')
                docc(cluster_docN_val);
            end
        end
    else
        warning('Agrupamiento de palabras y documentos no coincide: no se realiza doble agrupamiento');
    end

    % --- Convertir salidas a CPU ---
    cluster_termN = gather(cluster_termN_val);
    cluster_docN  = gather(cluster_docN_val);
    YPredictedN   = gather(YPredictedN_val);
    Accuracy      = gather(Accuracy_val);

    tiempo = toc;
    % fprintf('Tiempo total (clasif_nmf optimizada con salidas CPU): %.4f segundos\n', tiempo);
end
