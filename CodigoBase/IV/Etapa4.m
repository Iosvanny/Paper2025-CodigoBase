function [accuracy_value, precision_per_class, average_precision,recall_per_class, average_recall, f1_score, ...
    entropy_value, YPredictedN, weighted_precision, weighted_recall,weighted_f1_score,OS,...
    Silhouette_Index]=Etapa4(XTest,YTest, YPredicted, cluster_doc,matriz_de_confusion, supervisado,dimension_visualizacion)
    %Esta función generaliza la Etapa4 (Evaluación de la calidad de los métodos)

    %INPUTS
    % XTest = M (TFIDF) o parte de las columnas de M o conjunto de funciones de L2
    % YTest = true labels 
    % YPredicted = array de etiquetas predichas en la Etapa 2 
    % cluster_doc = clusters predichos en la Etapa 2
    % matriz_de_confusion = 'si' o 'no' (si quiere que se muestre la matriz de confusion) 
    % supervisado ='si' o 'no' (si el metodo de clasificacion fue supervisado [SVM, KNN] o no [NMF])
    % dimension_visualizacion = d>0 (dimensión del t-SNE)

    [accuracy_value, precision_per_class, average_precision,recall_per_class, average_recall, f1_score, entropy_value, YPredictedN, ...
    weighted_precision, weighted_recall,weighted_f1_score] = ...
    medidas_externas_new(YTest, YPredicted, matriz_de_confusion, supervisado);
    
  
    cluster_doc_new=reordenar_clusters_por_labels(cluster_doc,YTest,YPredictedN);
    [OS, Silhouette_Index] = medidas_internas(cluster_doc_new, XTest);
 
    
    comparar_clasificacion(XTest, YTest, YPredictedN, 'Dim', dimension_visualizacion, 'Method', 'tsne');
end