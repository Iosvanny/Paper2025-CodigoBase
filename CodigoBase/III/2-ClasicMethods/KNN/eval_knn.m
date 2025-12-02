function [XTest,YTest,YPredicted,cluster_doc,Accuracy,tiempo]=eval_knn(Representacion,Labels,c,k,percent_test,metric,m)
    %Esta función evalúa KNN clásico o funcional.

    %INPUT
    %.M = matriz TF-IDF o cell array de function handles
    %.Labels = vector de clases
    %.c = número de clases
    %.k = número de vecinos
    %.percent_test = % de datos para test (HoldOut)
    %.metric = distancia usada en KNN para las vecindades 'cosine' 'euclidean''cityblock' 'chebychev' (solo caso vectorial)
    %.m = # de documentos (cantidad de filas)

    if iscell(Representacion) && isa(Representacion{1}, 'function_handle')
        % Caso funciones (KNN funcional con distancia L2)
        fprintf('[INFO] Detectado input funcional. Usando KNN funcional (L^2)...\n');
        [XTest, YTest, YPredicted,Accuracy,tiempo] = knn_funcional(Representacion, Labels, c, k, percent_test,m);
        
    elseif isnumeric(Representacion)
        Representacion=Representacion';
        % Caso matriz TF-IDF (KNN clásico con fitcknn)
        fprintf('[INFO] Detectado input tipo matriz. Usando KNN clásico...\n');
        [XTest, YTest, YPredicted,Accuracy,tiempo] = knn(Representacion, Labels, c, k, percent_test, metric); % métrica fija
        XTest=XTest';
    else
        error('Tipo de dato no soportado para M. Debe ser matriz numérica o cell de function handles.');
    end
    cluster_doc=make_agrup_from_YPred(YPredicted);
end
