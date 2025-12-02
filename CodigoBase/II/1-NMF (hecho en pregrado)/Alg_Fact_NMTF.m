function [a,x,s,res_norm] = Alg_Fact_NMTF(Y,A_0,S_0,X_0, max_it,tol)
    %Método NMTF

    % tol=1E-3;
    A=A_0;
    S=S_0;
    X=X_0;
    for i=1:max_it
        A=A.*((Y*X'*S')./(A*S*X*Y'*A))
        X=X.*((S'*A'*Y)./(X*Y'*A*S*X))
        S=S.*((A'*Y*X')./(A'*A*S*X*X'))
    end
    a=A
    s=S
    x=X
    res=Y-a*s*x;
    res_norm=norm(res,'fro');
    %tiempo?
end

