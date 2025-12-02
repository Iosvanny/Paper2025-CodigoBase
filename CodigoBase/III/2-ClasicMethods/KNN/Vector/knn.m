function [XTest,YTest,YPredicted,Accuracy,tiempo]=knn(M,Labels,c,k,percent_test,metric)
    %Esta funcion aplica el método KNN a un conjunto de vectores

    %INPUT
    %.M = Matriz TFIDF
    %.labels = etiquetas reales para el entrenamiento
    %.c = numero de clases
    %.k = numero de vecinos
    %.percent_test = % de datos para el test
    %.metric = distancia usada en KNN para las vecindades 'cosine' 'euclidean''cityblock' 'chebychev'

    tic;
    fprintf('Algoritmo KNN Multiclase iniciado...\n');
    [m,n]=size(M);

    %Características y etiquetas
    X=M;
    Y=Labels;

    %Divide los datos en conjuntos de entrenamiento y prueba
    rng(0);
    cv=cvpartition(Y,"HoldOut",percent_test/100,"Stratify",true);

    XTrain=X(training(cv),:);
    YTrain=Y(training(cv),:);
    XTest=X(test(cv),:);
    YTest=Y(test(cv),:);

    classes=unique(Y);
    uniqueTrainClasses = unique(YTrain);
    numTrainClasses = numel(uniqueTrainClasses);

    if numTrainClasses < c
        warning('Solo %d de %d clases están presentes en el conjunto de entrenamiento.', numTrainClasses, c);
    end

    md1KNN=fitcknn(XTrain,YTrain,"NumNeighbors",k,"Distance",metric);
    YPredicted=predict(md1KNN,XTest);

    YPredictedA=string(predict(md1KNN,XTest));
    YTestA=string(YTest);
    Accuracy=sum(strcmp(YPredictedA,YTestA))/numel(YTest)*100;


    tiempo = toc;
    fprintf('Tiempo de ejecución: %.4f segundos\n', tiempo);

    % figure('Name','Matriz de Confusión para KNN','NumberTitle','off');
    % cm=confusionchart(YTestA, YPredictedA);
    % cm.RowSummary = 'row-normalized';
    % cm.ColumnSummary = 'column-normalized';
    % drawnow;
end
