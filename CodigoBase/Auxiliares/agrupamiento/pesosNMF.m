function pesos_term=pesosNMF(W,Y)
    %Esta funcion devuelve un vector con los pesos de los terminos (el mayor), obtenidos tras ser aplicada la factorizacion NMF

    %INPUTS
    %.W = matriz obtenida de la factorizacion NMF (que agrupa los terminos)
    %.Y = cell con los clusters
    
    [m,r]=size(W);
    [~,l]=size(Y);
    
    pesos_voc=zeros(1,m);
    for i=1:m
        pesos_voc(1,i)=max(W(i,:));
    end

    pesos_term=cell(1,l);
    for i=1:l
        pesos_term{i}=pesos_voc(Y{i})';
    end 
end