function [XTest, YTest, YPredicted,cluster_doc, Accuracy,tiempo] = eval_svm(M, Labels, c, percent_test,kernel,m)
    %Esta función evalúa SVM clásico o funcional.

    %INPUT
    %.M = matriz TF-IDF o cell array de function handles
    %.Labels = vector de clases
    %.c = número de clases
    %.percent_test = % de datos para test (HoldOut)
    %.Kernel a usar ('linear', 'rbf', 'polynomial')
    %.m = # de documentos (cantidad de filas)

    if issparse(M)
        M=full(M);
    end
    if iscell(M) && isa(M{1}, 'function_handle')
        fprintf('[INFO] Detected functional input. Using functional SVM (L2)...\n');
        [XTest, YTest, YPredicted, Accuracy,tiempo] = svm_mc_functional(M, Labels, c, percent_test, kernel, m);
        XTest=XTest';
    elseif isnumeric(M)
        M=M';
        fprintf('[INFO] Detected numeric input. Using classic SVM...\n');
        [XTest, YTest, YPredicted, Accuracy,tiempo] = svm_mc(M, Labels, c, percent_test, kernel);
        XTest=XTest';
    else
        error('Tipo de dato no soportado para M. Debe ser matriz numérica o cell de function handles.');
    end
    cluster_doc=make_agrup_from_YPred(YPredicted);
end
