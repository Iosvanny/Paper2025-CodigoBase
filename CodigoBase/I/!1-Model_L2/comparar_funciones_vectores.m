function errores = comparar_funciones_vectores(combinaciones, A, p, num_docs, l, informacion)
% Esta función compara la representación funcional de documentos (combinaciones)
% con sus vectores originales en A, evaluando cada función en p puntos
% sobre el subdominio [1, l]. Muestra subplots y devuelve errores L2.

    [m, n] = size(A);

    if l > m
        error('El valor de l no puede ser mayor que el número de filas de A.');
    end

    num_docs = min(num_docs, n);
    errores = zeros(1, num_docs);

    % Dominio restringido
    xq = linspace(1, l, p);

    figure('Name',informacion+string(" - Función L2 vs Vector"),'NumberTitle','off');
    for j = 1:num_docs
        f = combinaciones{j};
        fx = f(xq);  % Evaluar la función
        vec = interp1(1:l, full(A(1:l, j)), xq, 'linear', 0); % Vector sobre [1,l]

        % Error L2 normalizado
        errores(j) = norm(fx - vec, 2) / sqrt(p);

        % Subplot por documento
        subplot(ceil(sqrt(num_docs)), ceil(sqrt(num_docs)), j);
        plot(xq, fx, 'b', 'DisplayName', 'Función');
        hold on;
        plot(xq, vec, 'r--', 'DisplayName', 'Interpol. Vector');
        hold on;
        scatter(linspace(1,l,l),full(A(1:l, j)),10,"filled",'r','DisplayName', 'Vector');
        title(sprintf('Doc %d | Error normalizado L2: %.4f', j, errores(j)));
        xlabel('Término'); ylabel('Valor');
        legend('Location','best');
        grid on;
    end
    sgtitle(sprintf('Comparación en dominio [1, %d]: Función L2 vs Vector', l));
    drawnow;
end
