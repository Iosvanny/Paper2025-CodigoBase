function bow=preproc_bow(direccion_stopwords,direccion_documentos,gen_wordcloud) 
    %Esta funcion crea la BagOfWords y crea la wordcloud, a partir de una
    %direccion donde esten los documentos (por separado en una misma carpeta)    
    
    %INPUT
    %.direccion_stopwords = puede ser 'Predeterminadas' o 'Path' (poner dirección de nueva lista)
    %.direccion_documentos = 'Path' (poner dirección de la carpeta de los documentos)
    %.gen_wordcloud = "si" o "no"

    %STOPWORDS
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

    direccion_Stopwords=string(direccion_stopwords);
    bag_Stopwords=bagOfWords; %Se crea una Bag-Of-Words vacia

    if ~strcmp(direccion_Stopwords, 'Predeterminadas')

        readFcn=@extractFileText; 
        fds=fileDatastore(direccion_stopwords,'ReadFcn',readFcn); 
        bag_stopwords=bagOfWords; %Se crea una Bag-Of-Words vac?a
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


    %MODELO BoW
    fprintf('Creando modelo BOW\n\n');

    direccion_documents=string(direccion_documentos);%Toma la dirección de los documentos del Corpus
    readFcn=@extractFileText; 
    fds=fileDatastore(direccion_documents,'ReadFcn',readFcn); 
    bag=bagOfWords;
    while hasdata(fds) %En este ciclo el programa tokeniza las palabras de los documentos del Corpus 
        str=read(fds);
        document=erasePunctuation(lower(tokenizedDocument(str))); %erasePunctuation elimina los signos de puntuacion y los s?mbolos
                                                                  %LOWER convierte las palabras a min?sculas y 
                                                                  %tokenizedDocument transforma las palabras en tokens        
        document=regexprep(document, '\d+', '');
        bag=addDocument(bag,document);
    end

    bag=removeWords(bag,Stopwords);
    bag=removeShortWords(bag,2); %Elimina las palabras con 2 o menos letras
    bag=removeLongWords(bag,13); %Elimina las palabras con 13 letras o m?s letras
    %bag = removeWords(bag, pattern("-"));

    gen_wordcloud=string(gen_wordcloud);
    if strcmp(gen_wordcloud, 'si')
        fprintf('Generando WordCloud del modelo BOW\n\n');
        figure %Se muestra sola
        wordcloud(bag);
        title("Bag-Of-Words")   
        drawnow;
    end
    bow=bag;
    fprintf('Modelo BOW creado\n\n')

    % fprintf('Analizando propiedades del modelo BOW\n\n');
    % bow=bag; %Cargamos la variable "bag" de "Direccion"
    % top=topkwords(bow,10); %Muestra las 10 palabras m?s frecuentes
    % v=(bow.Vocabulary)';
end 