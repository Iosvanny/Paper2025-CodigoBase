function [XTest,YTest,YPredicted,cluster_term,cluster_doc, tiempo]=Etapa3(Representacion,M,bow,Y,metodologiaIII,...
    W,H,clases_KNN,k_KNN,percent_test_KNN,metric_KNN, clases_SVM, percent_test_SVM,kernel_SVM,clases_WSVM, percent_test_WSVM,...
    wavelet_type_WSVM,sigma_WSVM,gamma_WSVM)
    %Esta función generaliza la Etapa3 (Agrupamiento/Clasificación)

    % INPUTS
    % Representacion = M (en caso 'vectorial') o documentosL2 (en caso de ser L2)
    % M=TFIDF
    % bow = Bag of Words
    % Y = true labels
    % metodologiaIII = Metodos utilizados para la clasificacion/agrupamiento 'NMF' 'KNN' 'SVM' 'WSVM'
    % W, H = Factores de la factorizacion de M (vienen de NMF, NMTF, NWMF)
    % clases_KNN = # de clases en KNN (c>0)
    % k_KNN = # de vecinos en KNN (k>0)
    % percent_test_KNN = % de los datos para el test de clasificacion KNN (100-based)
    % metric_KNN = distancia usada en KNN para las vecindades 'cosine' 'euclidean''cityblock' 'chebychev'
    % clases_SVM = # de clases en SVM (c>0)
    % percent_test_SVM = % de los datos para el test de clasificacion SVM (100-based)
    % kernel_SVM = 'linear' 'rbf' 'polynomial'
    % clases_WSVM = # de clases en WSVM (c>0)
    % percent_test_WSVM = % de los datos para el test de clasificacion WSVM (100-based)
    % wavelet_type_WSVM = 'haar' 'sym4' 'morlet'  'coif1' 'db4' 'coif3' 'mexican_hat'
    % sigma_WSVM = Parámetro de escala s>0 (0.1<s<5)
    % gamma_WSVM = Parámetro de regularización del LS-SVM g>0 {0.01,0.1,1,10,100,1000,...}

    [m,n]=size(M);
    
    XTest=0;YTest=0;YPredicted=0;cluster_term=0;cluster_doc=0; tiempo=0;
        
    if metodologiaIII=='NMF' 
        [XTest,YTest,cluster_term,cluster_doc,YPredicted ,Accuracy,tiempo]=clasif_nmf(Representacion,W,H,bow,Y);

    elseif metodologiaIII== 'KNN' 
        [XTest,YTest,YPredicted,cluster_doc,Accuracy,tiempo]=eval_knn(Representacion,Y,clases_KNN,k_KNN,percent_test_KNN,metric_KNN,m);
        
    elseif metodologiaIII=='SVM' 
        [XTest, YTest, YPredicted,cluster_doc, Accuracy,tiempo] = eval_svm(Representacion, Y, clases_SVM, percent_test_SVM,kernel_SVM,m);
        
    elseif metodologiaIII=='WSVM'
        [XTest, YTest, YPredicted, cluster_doc,Accuracy,tiempo] = eval_lswsvm(Representacion, Y, percent_test_WSVM, wavelet_type_WSVM, clases_WSVM, sigma_WSVM,gamma_WSVM, m);
        
    end

end