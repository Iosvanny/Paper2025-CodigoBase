function [w,h,res_norm] = Alg_Fact_NMF(X,W_0,H_0,max_it,tol)
    %Método NMF
    
    %tol=1E-4;
    W=W_0;
    H=H_0;
    for i=1:max_it
        W=W.*((X*H')./(W*H*H'))
        H=H.*((W*X)./(W'*W*H))
    end
    w=W
    h=H
    res=X-w*h;
    res_norm=norm(res,'fro')
    %tiempo?
end







