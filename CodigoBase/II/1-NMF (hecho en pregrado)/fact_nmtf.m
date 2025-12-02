function [A,S,B,res,t,it,vector_error]=fact_nmtf(M,k,inic,alg,it,tol)
    %Esta función gestiona la factorización NMTF 
    
    %INPUT
    %.M = matriz a factorizar
    %.k = rango interno
    %.inic = método de inicialización
    %.alg = algoritmo de factorización NMTF
    %.it = número máximo de iteraciones
    %.tol = tolerancia del error absoluto entre iteraciones consecutivas

    tic
    if numel(find(M<0)) > 0
        error('La matriz a factorizar tiene elementos negativos.')
    end
    s=size(M);
    n=s(1);
    m=s(2);
    if strcmp(inic,'Aleatoria')
        Ai=rand([n k]);
        Si=rand([k k]);
        Bi=rand([k m]);
    end
    
    if strcmp(alg,'ActualizaciónMultiplicativaINMTF')
        [A,S,B,res,t0,it,vector_error]= act_mult_nmtf_I(M,Ai,Si,Bi,it,tol);
    end
    
    if strcmp(alg,'ActualizaciónMultiplicativaIINMTF')
        [A,S,B,res,t0,it,vector_error]= act_mult_NMTF_II(M,Ai,Si,Bi,it,tol);
    end
    
    t=toc;
end