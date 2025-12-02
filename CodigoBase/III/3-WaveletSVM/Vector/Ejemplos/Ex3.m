% Crear puntos 1D
x = linspace(-2, 2, 100)';
[X1, X2] = meshgrid(x, x);
diffs = X1 - X2;

% Kernel Haar
K_haar = arrayfun(@(z) haar_wavelet(z), diffs);

% Kernel Daubechies 4
K_db4 = arrayfun(@(z) db_wavelet(z, 'db4'), diffs);

% Visualización
figure;
subplot(1,2,1);
imagesc(x, x, K_haar);
title('Kernel Wavelet - Haar');
xlabel('x'); ylabel('y'); colorbar;

subplot(1,2,2);
imagesc(x, x, K_db4);
title('Kernel Wavelet - Daubechies 4');
xlabel('x'); ylabel('y'); colorbar;

sgtitle('Visualización de Kernels Wavelet');

% --- Función Haar ---
function val = haar_wavelet(x)
    if x >= 0 && x < 0.5
        val = 1;
    elseif x >= 0.5 && x < 1
        val = -1;
    else
        val = 0;
    end
end

% --- Función Daubechies (usando wavefun) ---
function val = db_wavelet(x, wname)
    [psi, x_vals] = wavefun(wname, 10);  % Obtener función wavelet
    % Asegurarse de que los puntos sean únicos
    [x_vals_unique, idx_unique] = unique(x_vals, 'stable');
    psi_unique = psi(idx_unique);
    % Interpolación segura
    val = interp1(x_vals_unique, psi_unique, x, 'linear', 0); 
end

