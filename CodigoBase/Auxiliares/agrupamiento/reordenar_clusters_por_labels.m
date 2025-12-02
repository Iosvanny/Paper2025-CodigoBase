function clusters_reordered = reordenar_clusters_por_labels(clusters_original,true_labels,labels_corrected)
   %Esta funcion reordena los clusteres si el algoritmo es no supervisado(como NMF), ya que puede que se les 
   % haya aplicado Munkres y obtenido un nuevo vector de etiquetas alineado con las clases existentes

    %INPUT
    %.clusters_original = clusteres generados a partir del agrupamiento de XTest
    %.true_labels = etiquetas verdaderas
    %.labels_corrected = etiquetas corregidas por Munkres

    k = numel(clusters_original);
    clases=unique(true_labels);
    clases=categorical(clases);
    class(clases);
    q=numel(clases);
    clusters_reordered = cell(1, k);

    for i=1:k
        if numel(clusters_original{i})>0
            true_class=labels_corrected(clusters_original{i}(1));
            position_true_class=find(clases==true_class);
            clusters_reordered{position_true_class}=clusters_original{i};
        end
    end
end
