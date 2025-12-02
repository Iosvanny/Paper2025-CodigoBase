function [W,H,res,t,it,vector_error]=fact_nmf(M,k,inic,alg,max_it,tol)
    %Esta función gestiona la factorización NMF
    
    %INPUT
    %.M = matriz a factorizar
    %.k = rango interno
    %.inic = método de inicialización
    %.alg = algoritmo de factorización NMF
    %.it = número máximo de iteraciones
    %.tol = tolerancia del error absoluto entre iteraciones consecutivas
    
    tic
    vector_error=zeros(1,max_it);
    if numel(find(M<0)) > 0
        error('La matriz a factorizar tiene elementos negativos.')
    end
    s=size(M);
    m=s(1);
    n=s(2);
    
    if strcmp(inic,'Aleatoria')
        Wi=rand([m k]);
        Hi=rand([k n]);
    end
    
    if strcmp(inic,'NNDSVD')
        [Wi,Hi,~]=Inic_NNDSVD(M,k);
    end
    
    if strcmp(alg,'ALS_MATLAB')
        fprintf('Algoritmo ALS-MATLAB iniciado\n');
        opts = statset('MaxIter', max_it, 'TolX', tol);
        [W,H]=nnmf(M,k,"W0",Wi,"H0",Hi,'options', opts);
        res=M-W*H;
        res_norm=norm(res,'fro');
        for i=1:max_it
            vector_error(1,i)=res_norm;
        end
        it=max_it;
    end

    if strcmp(alg,'Mult_MATLAB')
        fprintf('Algoritmo Mult-MATLAB iniciado\n');
        opts = statset('MaxIter', max_it, 'TolX', tol);
        [W,H]=nnmf(M,k,"W0",Wi,"H0",Hi,'Algorithm','mult','options', opts);
        res=M-W*H;
        res_norm=norm(res,'fro');
        for i=1:max_it
            vector_error(1,i)=res_norm;
        end
        it=max_it;
    end
    
    if strcmp(alg,'Clásica_LEE')
        fprintf('Algoritmo NMF-Lee (Clásico) iniciado\n');
       [W,H,res,t,it,vector_error]=act_mult_nmf_I(M,Wi,Hi,max_it,tol);
    end
    
    if strcmp(alg,'ACLSNMF')
        fprintf('Algoritmo ACLS-NMF iniciado\n');
        [W,H,res,t,it,vector_error] = acls(M,Wi,0.6,0.6,max_it,tol);
    end
    
    if strcmp(alg,'AHCLSNMF')
        fprintf('Algoritmo AHCLS-NMF iniciado\n');
        [W,H,res,t,it,vector_error] = ahcls(M,Wi,0.6,0.6,0.6,0.6,max_it,tol);
    end 
    t=toc;
end