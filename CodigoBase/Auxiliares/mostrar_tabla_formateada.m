function mostrar_tabla_formateada(T, titulo)
    %Esta función hace que se muestre la tabla T de manera más elegante

    %INPUT
    %.T = Tabla
    %.titulo = Título de la tabla

    % Convierte tabla a texto string
    datos = [T.Properties.VariableNames; table2cell(T)];
    datos = string(datos);

    [nRows, nCols] = size(datos);
    colWidths = max(strlength(datos), [], 1) + 2;

    % Línea horizontal
    linea = ['+', strjoin(arrayfun(@(w) repmat('-',1,w), colWidths, 'UniformOutput', false), '+'), '+'];

    % Título
    totalWidth = sum(colWidths) + nCols + 1;
    fprintf('%s\n', repmat('-', 1, totalWidth));
    fprintf('|%s|\n', center_ascii_text(titulo, totalWidth - 2));
    fprintf('%s\n', linea);

    % Alineación derecha para columnas numéricas
    columnas_derecha = ismember(T.Properties.VariableNames, {'Valor', 'k_vecinos'});

    for i = 1:nRows
        for j = 1:nCols
            txt = datos(i,j);
            ancho = colWidths(j);
            espacio = ancho - strlength(txt);

            if i == 1  % Encabezado centrado
                izq = floor(espacio/2);
                der = ceil(espacio/2);
                fprintf('|%s%s%s', repmat(' ',1,izq), txt, repmat(' ',1,der));
            else
                if j <= length(columnas_derecha) && columnas_derecha(j)
                    fprintf('|%s%s', repmat(' ',1,espacio), txt);  % derecha
                else
                    fprintf('| %s%s', txt, repmat(' ',1,espacio-1));  % izquierda
                end
            end
        end
        fprintf('|\n');
        if i == 1
            fprintf('%s\n', linea);
        end
    end
    fprintf('%s\n', linea);
end

function txt_out = center_ascii_text(txt, width)
    padding = width - strlength(txt);
    left = floor(padding/2);
    right = ceil(padding/2);
    txt_out = [repmat(' ',1,left), char(txt), repmat(' ',1,right)];
end

