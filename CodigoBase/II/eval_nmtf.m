function [W,S,H,res,t,it,vector_error]=eval_nmtf(M, r, metodonmtf, iter_max,tol)
    %Esta función realiza la factorización NMF en dependencia del método elegido

    %INPUT
    %.M = matriz TFIDF
    %.r = Rango Interno
    %.metodonmf = Tipo de factorizacion
    %.it = Numero de iteraciones
    %.T = TipeShifts (CNMF)
    %.tol = tolerancia al error absoluto entre dos aproximaciones consecutivas
    
    tic
    if metodonmtf == "ONMTF-I"
        fprintf('Algoritmo O-NMTF (I) iniciado\n');
        [W,S,H,res,t,it,vector_error]=fact_nmtf(M,r,'Aleatoria','ActualizaciónMultiplicativaINMTF',iter_max,tol);
    end

    if metodonmtf == "ONMTF-II"
        fprintf('Algoritmo O-NMTF (II) iniciado\n');
        [W,S,H,res,t,it,vector_error]=fact_nmtf(M,r,'Aleatoria','ActualizaciónMultiplicativaIINMTF',iter_max,tol);
    end
    
    res=norm(res,'fro');
    t=toc;
end