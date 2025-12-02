function [M,m,n]=TFIDF(bow,tf,idf)
    %Esta función crea la matriz TFIDF a partir del BagOfWords, y los pesos tf,idf

    %INPUTS:
    %bow= Bag of Words
    %tf='log' 'binary' 'raw'
    %idf='normal' 'unary' 'smooth' 'max'

    N=tfidf(bow,'TFWeight',tf,'IDFWeight',idf);
    M=N';
    [m,n]=size(M);
end