function X = ec_mat(A,B)
    %Función para resolver ecuaciones matriciales Ax=B
    
    s_1=size(A);
    s_2=size(B);
    n=s_1(2);
    p=s_2(2);
    x=zeros([n p]);
    for i=1:p
        x(:,i)=linsolve(A,B(:,i));
    end
    X=x;
end