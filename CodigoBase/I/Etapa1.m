function [Representacion,M,bow,true_labels,m,n]=Etapa1(tipo_de_representacion, direccion_stopwords,estructura_docs ,...
    direccion_docs, columna_textos, columna_labels, gen_wordcloud,tf,idf,orden_spline,tipo_nudo,graficar_docs_L2,numgraf_docs_L2)
    %Esta función generaliza la Etapa1 (Pre-Procesamiento)

    % INPUTS:
    % tipo_de_representacion = "vectorial" o "L2"
    % direccion_stopwords = "Predeterminadas" o "Path"
    % estructura_docs = "sueltos" o "csv"
    % direccion_docs:
        % Si estan sueltos = Path
        % Si estan en csv = Path\documento.csv
    % columna_textos 
        % Si estan sueltos = 0
        % Si estan en csv = # de la columna donde se encuentran los textos
    % columna_labels
        % Si estan sueltos = 0
        % Si estan en csv = # de la columna donde se encuentran las labels
    % gen_wordcloud = "si" o "no" (es para generar un wordcloud)
    % tf = "log" "binary" "raw"
    % idf = "normal" "unary" "smooth" "max"
    % orden_spline 
        % Si es vectorial = 0
        % Si es L2 = #natural que indica el orden del spline (2,3,4,...) 
    % tipo_nudo 
        % Si es vectorial = 0
        % Si es L2 = "uniforme" o "abierto"
    % graficar_docs_L2=
        % Si es vectorial = 0
        % Si es L2 = "si" o "no"
    % numgraf_docs_L2
        % Si es vectorial = 0
        % Si es L2 = # natural n (1<n<11)


    if estructura_docs=="sueltos"
        bow=preproc_bow(direccion_stopwords,direccion_documentos,gen_wordcloud);
        true_labels=0;
    elseif estructura_docs=="csv"
        [bow,true_labels]=read_csv(direccion_stopwords, direccion_docs, columna_textos, columna_labels, gen_wordcloud);
    end

    [M,m,n]=TFIDF(bow,tf,idf);

    if tipo_de_representacion=="vectorial"
        Representacion=M;
    elseif tipo_de_representacion=="L2"
        B_spline = BSpline(M, orden_spline, tipo_nudo);
        Representacion=Modelo_L2(M, B_spline);
        if graficar_docs_L2=='si'
            graph_documentsL2(Representacion,B_spline,1,numgraf_docs_L2)
        end
    end

    
    