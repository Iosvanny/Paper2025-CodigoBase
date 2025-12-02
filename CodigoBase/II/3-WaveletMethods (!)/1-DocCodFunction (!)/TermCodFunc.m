function tcf = TermCodFunc(M)
    % TermCodFunc - Genera el vector de ordenamiento TCF basado en correlación entre términos
    % M: matriz TF-IDF (términos x documentos)

    if gpuDeviceCount > 0
        M = gpuArray(M);  % Usar GPU si está disponible
    else
        warning('No hay GPU disponible. Ejecutando en CPU.');
    end

    [m, ~] = size(M);

    % Paso 1: Matriz de correlación término-término
    C = M * M';

    % Paso 2: Normalización tipo coseno
    normas = sqrt(diag(C));                 % ||x|| por término
    Mnorm = C ./ (normas * normas' + eps);  % Agrega eps para evitar división por 0

    % Paso 3: Seleccionar término inicial (menor promedio de similitud)
    prom = mean(Mnorm, 2);
    [~, primero] = min(prom);

    % Paso 4: Ordenamiento encadenado greedy
    tcf = zeros(1, m);
    usado = false(1, m);
    tcf(1) = primero;
    usado(primero) = true;
    actual = primero;

    for i = 2:m
        fila = Mnorm(actual, :);
        fila(usado) = -Inf;  % Penaliza términos ya usados
        [~, siguiente] = max(fila);
        tcf(i) = siguiente;
        usado(siguiente) = true;
        actual = siguiente;
    end

    % Traer de GPU
    tcf = gather(tcf);
end




