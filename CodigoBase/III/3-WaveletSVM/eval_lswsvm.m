function [XTest, YTest, YPredicted, cluster_doc,Accuracy,tiempo] = eval_lswsvm(M, Labels, percent_test, wavelet_type, c, sigma,gamma, m)
    % Esta función realiza el método LS-WSVM: usa automáticamente la versión vectorial o funcional
    
    % INPUT
    %.M = matriz TF-IDF o cell array de funciones
    %.Labels = etiquetas de clase
    %.percent_test = porcentaje para partición HoldOut
    %.wavelet_type = wavelet para el kernel
    %.c = número de clases
    %.sigma = Parametro de dispersion del kernel wavelet
    %.gamma = Parametro de regularizacion de la LS-SVM
    %.m = # de términos (cantidad de filas)

    if iscell(M) && isa(M{1}, 'function_handle')
        fprintf('[INFO] Detected functional input. Usando LS-WSVM funcional...\n');
        [XTest, YTest, YPredicted, Accuracy,tiempo] = LS_WSVM_functional(M, Labels, percent_test, wavelet_type, c, sigma, gamma, m);
        XTest=XTest';
    elseif isnumeric(M)
        fprintf('[INFO] Detected numeric input. Usando LS-WSVM vectorial...\n');
        [XTest, YTest, YPredicted, Accuracy,tiempo] = LS_WSVM_multiclase(M, Labels, percent_test, wavelet_type, c, sigma, gamma);

    else
        error('Tipo de entrada M no reconocido. Debe ser una matriz o un cell array de funciones.');
    end
    cluster_doc=make_agrup_from_YPred(YPredicted);
end
