function [W,H,res,t,it,vector_error]=eval_nmf(M, r, metodonmf, it, T,tol)
    %Esta función realiza la factorización NMF en dependencia del método elegido

    %INPUT
    %.M = matriz TFIDF
    %.r = Rango Interno
    %.metodonmf = Tipo de factorizacion
    %.it = Numero de iteraciones
    %.T = TipeShifts (CNMF)
    %.tol = tolerancia al error absoluto entre dos aproximaciones consecutivas
    
    tic
    if metodonmf == "NMF-LEE"
       [W,H,res,t,it,vector_error]=fact_nmf(M,r,"NNDSVD",'Clásica_LEE',it,tol);
    end
    
    if metodonmf == "Mult-MATLAB"
       [W,H,res,t,it,vector_error]=fact_nmf(M,r,"NNDSVD",'Mult_MATLAB',it,tol);
    end

    if metodonmf == "ALS-MATLAB"
       [W,H,res,t,it,vector_error]=fact_nmf(M,r,"NNDSVD",'ALS_MATLAB',it,tol);
    end

    if metodonmf == "ACLSNMF"
       [W,H,res,t,it,vector_error]=fact_nmf(M,r,"NNDSVD",'ACLSNMF',it,tol);
    end

    if metodonmf == "AHCLSNMF"
       [W,H,res,t,it,vector_error]=fact_nmf(M,r,"NNDSVD",'AHCLSNMF',it,tol);
    end

    if metodonmf == "CNMF"
        [W, H, res,vector_error] = CNMF(M, r, T, it,tol);
    end
    
    if metodonmf == "CNVX"
       [W, H, res,vector_error] = CNVX_NMF(M, r, it,tol);
    end
    
    if metodonmf == "NMF-Proy"
        [W, H, res,vector_error] = NMF_Proyectiva(M, r, it,tol);
    end
    
    res=norm(res,'fro');
    t=toc;
end