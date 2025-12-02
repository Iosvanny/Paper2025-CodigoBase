% function [XTest,YTest,YPredicted, Accuracy,tiempo]=svm_mc(M,Labels,c,percent_test,kernel)
%     %SVM multiclase usando vectores
% 
%     % INPUT
%     %.M = matriz (vectores en columna)
%     %.Labels = Etiquetas de clase (numéricas o string)
%     %.c = Número de clases
%     %.percent_test = Porcentaje del conjunto de prueba
%     %.kernel = Kernel a usar ('linear', 'rbf', 'polynomial')
% 
%     tic;
%     fprintf('Algoritmo SVM Multiclase iniciado...\n');
% 
%     [m,n]=size(M);
% 
%     %Características y etiquetas
%     X=M;
%     Y=Labels;
% 
%     % Dividir en entrenamiento / prueba
%     rng(0);
%     cv=cvpartition(Y,"HoldOut",percent_test/100,'Stratify', true);
% 
%     XTrain=X(training(cv),:);
%     YTrain=Y(training(cv),:);
%     XTest=X(test(cv),:);
%     YTest=Y(test(cv),:);
% 
%     [mtrain,ntrain]=size(XTrain);
%     [mtest,ntest]=size(XTest);
% 
%     classes=unique(Y);
%     SVMModels=cell(c,1);
% 
%     for j=1:c
%         indx=strcmp(YTrain,classes(j));
%         SVMModels{j}=fitcsvm(XTrain,indx,"ClassNames",[false true], "Standardize", true,...
%             "KernelFunction",kernel);
%     end
% 
%     %Predict
%     mtest;
%     Scores=zeros(mtest,c);
% 
%     for j=1:c
%         [~,score]=predict(SVMModels{j},XTest);
%         Scores(:,j)=score(:,2);
%     end
% 
%     [~,YPredicted]=max(Scores,[],2);
%     YPredicted=classes(YPredicted);
% 
%     Accuracy=sum(strcmp(YPredicted,YTest))/numel(YTest)*100;
% 
%     tiempo = toc; 
%     fprintf('Tiempo de ejecución: %.4f segundos\n', tiempo);
% 
%     % figure('Name','Matriz de Confusión para SVM Multi-Clase','NumberTitle','off');
%     % cm=confusionchart(YTest, YPredicted);
%     % cm.RowSummary = 'row-normalized';
%     % cm.ColumnSummary = 'column-normalized';
%     % drawnow;
% 
% end


function [XTest,YTest,YPredicted, Accuracy,tiempo] = svm_mc(M,Labels,c,percent_test,kernel)
    % SVM multiclase optimizado con Parallel Pool
    tic;
    fprintf('Algoritmo SVM Multiclase (Optimizado ParPool)...\n');

    X = M; Y = Labels;
    rng(0);
    cv = cvpartition(Y, "HoldOut", percent_test/100, 'Stratify', true);

    XTrain = X(training(cv),:);
    YTrain = Y(training(cv),:);
    XTest  = X(test(cv),:);
    YTest  = Y(test(cv),:);

    classes = unique(Y);
    SVMModels = cell(c,1);

    if isempty(gcp('nocreate'))
        parpool; % Inicializa Parallel Pool si no está activo
    end

    % --- Entrenamiento en paralelo ---
    parfor j = 1:c
        indx = strcmp(YTrain, classes(j));
        SVMModels{j} = compact(fitcsvm(XTrain, indx, ...
            "ClassNames", [false true], ...
            "Standardize", true, ...
            "KernelFunction", kernel, ...
            "KernelScale", "auto"));
    end

    % --- Predicciones ---
    Scores = zeros(size(XTest,1), c);
    parfor j = 1:c
        [~, score] = predict(SVMModels{j}, XTest);
        Scores(:,j) = score(:,2);
    end

    [~, YPredIdx] = max(Scores, [], 2);
    YPredicted = classes(YPredIdx);

    Accuracy = sum(strcmp(YPredicted,YTest)) / numel(YTest) * 100;
    tiempo = toc;
    % fprintf('Tiempo de ejecución: %.4f segundos\n', tiempo);
end
