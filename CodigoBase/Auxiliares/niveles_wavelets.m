function [niveles,max_niveles,niv_min] = niveles_wavelets(M, lista_wavelets, modo)
% niveles_wavelets_v2 - Determina los niveles de descomposición posibles
% para diferentes wavelets sobre una matriz M
%
% INPUT:
%   M              - matriz de datos (TFIDF, etc.)
%   lista_wavelets - cell array con nombres de wavelets (ej: {'haar','db4'})
%   modo           - '1D' o '2D':
%                     '1D' → análisis por columna (usa nfilas)
%                     '2D' → análisis sobre matriz completa (usa [nfilas, ncol])
%
% OUTPUT:
%   niveles - vector [1, 2, ..., Q] donde Q es el nivel máximo de descomposición posible

    if nargin < 3
        modo = '1D';
    end

    [m, n] = size(M);
    max_niveles = zeros(1, numel(lista_wavelets));
    niv_min = zeros(1, numel(lista_wavelets));

    for i = 1:numel(lista_wavelets)
        wname = lista_wavelets{i};
        niv_min(i)=longitud_minima_wavelet(wname);
        try
            switch lower(modo)
                case '1d'
                    max_niveles(i) = wmaxlev(m, wname);  % análisis por columna
                case '2d'
                    max_niveles(i) = min(wmaxlev(m, wname), wmaxlev(n, wname));  % 2D
                otherwise
                    error('Modo "%s" no reconocido. Usa "1D" o "2D".', modo);
            end
        catch
            warning('Wavelet "%s" no válida o no compatible con tamaño %dx%d.', wname, m, n);
            max_niveles(i) = 0;
        end
    end

    Q = max(max_niveles);
    if Q == 0
        error('No se pudo determinar ningún nivel válido de descomposición.');
    end

    niveles = 1:Q;
end

function Lmin = longitud_minima_wavelet(wavelet_name)
    % Devuelve la longitud mínima de señal necesaria para aplicar 1 nivel
    try
        [Lo_D, ~] = wfilters(wavelet_name);
        Lmin = length(Lo_D);
    catch
        error('Wavelet "%s" no válida o no disponible.', wavelet_name);
    end
end