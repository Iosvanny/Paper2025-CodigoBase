function [bow,labels]=read_csv(direccion_stopwords, direccion_csv, columna_textos, columna_labels, gen_wordcloud) 
    %Esta funcion crea la BagOfWords y crea la wordcloud, a partir del path
    %de un archivo csv donde se encuentra el corpus

    %INPUT
    %.direccion_stopwords = puede ser 'Predeterminadas' o 'Path' (poner dirección de nueva lista)
    %.direccion_csv = 'Path' (poner dirección del csv)
    %.columna_textos = columna del csv donde estan los textos
    %.columna_labels = columna del csv donde estan las etiquetas
    %.gen_wordcloud = "si" o "no"

    % Ruta completa al archivo 
    filename = string(direccion_csv);
    direccion_stopwords=string(direccion_stopwords);
    gen_wordcloud=string(gen_wordcloud);

    % Leer tabla completa
    data = readtable(filename, 'TextType', 'string');
    
    texts = data{:,columna_textos};      
    labels = data{:,columna_labels};    
    
    texts = regexprep(texts, '\x{0301}', '');   % Elimina acento suelto
    texts = strrep(texts, '-', '');             % Elimina guiones

    bow=bagOfWords;
    document=erasePunctuation(lower(tokenizedDocument(texts))); %erasePunctuation elimina los signos de puntuacion y los s?mbolos
                                                                  %LOWER convierte las palabras a min?sculas y 
                                                                  %tokenizedDocument transforma las palabras en tokens        
    document=regexprep(document, '\d+', '');
    bow=addDocument(bow,document);
    
    S_pred=["a","acá","además","ahí","al","algo","algún","alguna","alguno","algunas","algunos","allá","allí","ambos","ante","antes",...
    "aquel","aquella","aquello","aquellas","aquellos","aquí","arriba","así","atrás","aún","aunque","bien","cada","casi",...
    "como","con","cual","cuál","cuales","cuáles","cualquier","cualquiera","cualesquiera","cuan","cuán","cuando","cuándo","cuanto",...
    "cuanta","cuánto","cuánta","de","del","demás","desde","donde","dónde","dos",...
    "e","el","él","ella","ello","ellas","ellos","en","entre","eres","es","esa","ese","esas","eso",...
    "esos","esta","está","estas","este","esto","estos","etc","fue","ha","hace","hacia","han","hasta","la","le","les","lo","las","los","más","me","mi","mí",...
    "mis","mientras","mismo","muy","ni","no","nos","nosotras","nosotros","nuestra","nuestro","nuestras","nuestros",...
    "o","otro","otra","otros","otras","para","pero","por","porque","pues","que","qué","quien","quién","se","según","ser","si","sí","siempre","siendo",...
    "sin","sino","sobre","solo","son","sr","sra","sres","sta","su","sus","también","tan","te","tiene","tras","todo","todos","tu","tú","tus","un","una","uno","unas","unos",...
    "usted","ustedes","vosotras","vosotros","vuestra","vuestro","vuestras","vuestros","y","ya","yo"];%Estas son las StopWords
    
    if ~strcmp(direccion_stopwords, 'Predeterminadas')

        readFcn=@extractFileText; 
        fds=fileDatastore(direccion_stopwords,'ReadFcn',readFcn); 
        bag_stopwords=bagOfWords; %Se crea una Bag-Of-Words vacía
        while hasdata(fds) %En este ciclo el programa tokeniza las palabras de los documentos del Corpus 
            str=read(fds);
            document=erasePunctuation(lower(tokenizedDocument(str))); %erasePunctuation elimina los signos de puntuacion y los s?mbolos
                                                                      %LOWER convierte las palabras a min?sculas y 
                                                                      %tokenizedDocument transforma las palabras en tokens                                                                                                                     
            bag_stopwords=addDocument(bag_stopwords,document);
        end
        Stopwords=(bag_stopwords.Vocabulary)';
    else 
        Stopwords=S_pred';
    end

    bow=removeWords(bow,S_pred); %Elimina los elementos que componen la lista "segunda componente"
    bow=removeShortWords(bow,2); %Elimina las palabras con 2 o menos letras
    bow=removeLongWords(bow,13); %Elimina las palabras con 13 letras o m?s letras


    % fprintf('Analizando propiedades del modelo BOW\n\n');
    % top=topkwords(bow,10); %Muestra las 10 palabras m?s frecuentes
    % v=(bow.Vocabulary)';
    
    gen_wordcloud=string(gen_wordcloud);
    if strcmp(gen_wordcloud, 'si')
        fprintf('Generando WordCloud del modelo BOW\n\n');
        figure;
        wordcloud(bow);
        title("Bag-Of-Words") 
        drawnow;
    end
    
    fprintf('Modelo BOW creado\n\n')
end

