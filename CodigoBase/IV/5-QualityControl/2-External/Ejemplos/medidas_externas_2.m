function [accuracy_value, precision_per_class, average_precision, recall_per_class, average_recall, f1_score, ...
          purity_value, entropy_value,YPredictedN] = medidas_externas_new(true_labels, YPredicted, matriz_de_confusion,supervisado)

    % Asegurar vectores columna
    true_labels = true_labels(:);
    YPredicted = YPredicted(:);

    unique_classes=unique(true_labels);

    %Preliminares
    q=numel(unique(true_labels));
    k=numel(unique(YPredicted));
    N=numel(true_labels);
    YPredicted;
    
    Intersecciones=zeros(q,k); %Contiene los n_j^i
    ElemClust=zeros(1,k); %Contiene los n_j
    ElemClass=zeros(1,q); %Contiene los m_i
    
     % Accuracy 
    [accuracy_value, YPredicted]=accuracy_func(true_labels,YPredicted,supervisado);
    YPredicted;
    
    
    clases=make_agrup_from_YPred(true_labels);
    clusters=make_agrup_from_YPred(YPredicted);

    %Llenando ElemClust 
    for j=1:k
        ElemClust(1,j)=numel(clusters{j});
    end

    %Llenando ElemClass 
    for i=1:q
        ElemClass(1,i)=numel(clases{i});
    end

    %Llenando Intersecciones 
    for i=1:q
        for j=1:k
            Intersecciones(i,j)=numel(intersect(clases{i},clusters{j}));
        end
    end
    % size(clases)
    % size(clusters)

    % Precisión por clase
    precisionvec=zeros(1,q); %Contiene la precision de cada clase
   
    for i=1:q
        precisionvec_class=zeros(1,k);
        for j=1:k
            precisionvec_class(1,j)=Intersecciones(i,j)/ElemClust(1,j);
        end
        [precisionvec(1,i),bestclust_p(1,i)]=max(precisionvec_class);
    end
    average_precision=1/q*sum(precisionvec)*100; 
    precision_per_class=precisionvec*100;

    % Recall por clase 
    recallvec=zeros(1,q); %Contiene los recall por clase
    bestclust_r=zeros(1,q); %contiene la posicion de los clusters que tienen mejor recall para cada clase
    for i=1:q
        % i
        recallvec_class=zeros(1,k);
        for j=1:k
            % j
            % Intersecciones(i,j)
            % intersect(clases{i},clusters{j})
            % ElemClass(1,i)
            % clases{i}
            recallvec_class(1,j)=Intersecciones(i,j)/ElemClass(1,i);
        end 
        [recallvec(1,i),bestclust_r(1,i)]=max(recallvec_class);
    end
    % recallvec
    average_recall=1/q*sum(recallvec)*100;
    recall_per_class=recallvec*100;
    

    % F1-score global 
    if average_precision + average_recall > 0
        f1_score = 2 * (average_precision * average_recall) / (average_precision + average_recall);
    else
        f1_score = 0;
    end

    % Entropía
    Entvec=zeros(1,k); %Almacena la entropia de los clusteres
    sumando_entropyc=zeros(1,q);
    for j=1:k
        for i=1:q
            if Intersecciones(i,j)>0
                sumando_entropyc(1,i)=Intersecciones(i,j)/ElemClust(1,j)*log(Intersecciones(i,j)/ElemClust(1,j));
            else
                sumando_entropyc(1,i)=0;      
            end
        end
        Entvec(1,j)=-1/log(q)*sum(sumando_entropyc);
    end
    sumando_entropy=zeros(1,k);
    for j=1:k
        sumando_entropy(1,j)=ElemClust(1,j)/N*Entvec(1,j);
    end
    sumando_entropy;
    entropy_value=sum(sumando_entropy);
    

    % Pureza (clases) 
    purezavec=zeros(1,q);
    for i=1:q
        purezavec(1,i)=ElemClass(1,i)/N*precisionvec(1,i);
    end
    purity_value=sum(purezavec)*100;
    
    YTestA=string(true_labels);
    YPredictedA=string(YPredicted);

    if matriz_de_confusion=='si'
        figure('Name','Matriz de Confusión','NumberTitle','off');
        confusionchart(YTestA, YPredictedA);
        drawnow;
    end

    % Tabla resumen por clase (AGREGAR LOS MEJORES GRUPOS POR CLASE EN CUANTO A PRECISION)
    fprintf('--- Métricas externas por clase ---\n\n');
    metrics_table = table(unique_classes,precision_per_class', recall_per_class', ...
        'VariableNames', {'Clase','Precision (%)', 'Recall (%)'});
    disp(metrics_table);

    % Resumen global 
    fprintf('\n--- Métricas externas globales ---\n\n');
    fprintf('Accuracy:           %.2f%%\n', accuracy_value);
    fprintf('Precisión promedio: %.2f%%\n', average_precision);
    fprintf('Recall promedio:    %.2f%%\n', average_recall);
    fprintf('F1-score:           %.2f%%\n', f1_score);
    fprintf('Pureza (Purity):    %.2f%%\n', purity_value);
    fprintf('Entropía:           %.4f bits\n', entropy_value);
end
