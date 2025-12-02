function table_docs = docc(cluster_doc)
    
    r = numel(cluster_doc);
    colNames = "ClusterDoc_" + string(1:r);
    
    % Conversión directa a tabla
    table_docs = cell2table(cluster_doc, 'VariableNames', colNames);
end
