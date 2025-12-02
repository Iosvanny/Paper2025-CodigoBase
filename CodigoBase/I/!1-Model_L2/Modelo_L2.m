function combinaciones = Modelo_L2(A, B_spline)
   %Esta función genera la representación del modelo BoW, dado por la
   %matriz A (TFIDF) y la base B-Spline

    %INPUT
    %.A = matriz TFIDF
    %.B_spline  = base B-spline usada en la representación 

    tic;
    fprintf('Representación de documentos en L2 iniciada...\n');

    [m, n] = size(A);
    combinaciones = cell(1, n);

    for j = 1:n
        coeficientes = A(:, j);
        if any(~isfinite(coeficientes))
            error('Coeficientes no finitos en columna %d de A', j);
        end
        combinaciones{j} = @(x) eval_doc(coeficientes, B_spline, x);
    end

    fprintf('Tiempo de ejecución: %.4f segundos\n', toc);
end

function y = eval_doc(coeficientes, B_spline, x)
    x = x(:);  % Asegura vector columna
    ab = fnbrk(B_spline, 'interval');
    a = ab(1); b = ab(2);

    % Recorte suave dentro del dominio del spline
    x = min(max(x, a), b);

    valores_base = fnval(B_spline, x);

    % Validación final
    if any(~isfinite(valores_base(:)))
        error('fnval devolvió NaN o Inf: revisar base B-spline o dominio.');
    end

    y = coeficientes' * valores_base;
end
