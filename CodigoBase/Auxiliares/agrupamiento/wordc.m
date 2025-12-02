function cluster_term_words = wordc(vocabulary, cluster_term, pesos_term, nombre_clases, wordclouds, tablas, informacion)
    % Optimizada: GPU en cálculos, CPU para gráficos
    
    r = numel(cluster_term);
    cluster_term_words = cell(1, r);

    if strcmp(wordclouds, 'si')
        nombre_figura = string('Wordclouds por Cluster: ') + string(informacion);
        figure('Name', nombre_figura, 'IntegerHandle', 'on', 'NumberTitle', 'on');
    end

    % Calcular top palabras y pesos (GPU si posible)
    for i = 1:r
        cluster_name = nombre_clases(i);
        cluster_term_words{i} = vocabulary(cluster_term{i});
        Palabras = cluster_term_words{i}';
        
        Pesos = pesos_term{i};
        Pesos_gpu = gpuArray(Pesos); % GPU para maxk
        
        % Top 20 usando GPU
        k = min(30, numel(Pesos_gpu));
        [Pesos_top, idx] = maxk(Pesos_gpu, k);
        Pesos_top = gather(Pesos_top); % bajar a CPU para tablas y gráficos
        idx = gather(idx);

        Palabras_top = Palabras(idx);

        % --- Wordclouds ---
        if strcmp(wordclouds, 'si')
            subplot(ceil(sqrt(r)), ceil(r / ceil(sqrt(r))), i);
            T_wc = table(Palabras_top, Pesos_top);
            wordcloud(T_wc, 'Palabras_top', 'Pesos_top');
            titulo = string('Cluster ') + string(i) + string(': ') + string(cluster_name);
            title(sprintf(titulo));
        end

        % --- Tablas ---
        if strcmp(tablas, 'si')
            T = table(Palabras_top, Pesos_top, ...
                'VariableNames', ["Palabras", "Pesos"]);
            fprintf('\nCluster %d:\n', i);
            disp(T);
        end
    end
end
