function [cluster_term, cluster_doc] = clusterNMF(W,H)
    % GPU
    
    r = size(W,2);
    
    % Argmax de W por fila (en GPU si W está en gpuArray)
    [~, idx_terms] = max(W, [], 2);
    
    % Argmax de H por columna (en GPU si H está en gpuArray)
    [~, idx_docs]  = max(H, [], 1);
    
    % Preasignar celdas
    cluster_term = cell(1,r);
    cluster_doc  = cell(1,r);
    
    % Convertir índices a CPU (celdas no soportan GPU)
    idx_terms = gather(idx_terms);
    idx_docs  = gather(idx_docs);
    
    for i = 1:r
        cluster_term{i} = find(idx_terms == i)';
        cluster_doc{i}  = find(idx_docs  == i);
    end
end
