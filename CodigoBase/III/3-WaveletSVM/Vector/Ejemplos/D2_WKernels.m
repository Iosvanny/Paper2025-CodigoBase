% Crear puntos de prueba
x = linspace(-2, 2, 200)';
[X1, X2] = meshgrid(x, x);
R = X1 - X2;  % Diferencias

% Parámetro de escala
sigma = 1;

% Funciones wavelet kernel
morlet_kernel = @(r) cos(1.75 * r / sigma) .* exp(-(r.^2) / (2 * sigma^2));
mexican_hat_kernel = @(r) (1 - (r.^2 / sigma^2)) .* exp(-(r.^2) / (2 * sigma^2));

% Haar kernel
haar_wavelet = @(x) double((x >= 0 & x < 0.5)) - double((x >= 0.5 & x < 1));
haar_kernel = @(r) arrayfun(@(z) haar_wavelet(z / sigma), r);

% Daubechies 4 (db4) kernel
[psi_db4, x_vals_db4] = wavefun('db4', 10);
[x_vals_unique_db4, idx_db4] = unique(x_vals_db4, 'stable');
psi_unique_db4 = psi_db4(idx_db4);
db4_wavelet = @(x) interp1(x_vals_unique_db4, psi_unique_db4, x, 'linear', 0);
db4_kernel = @(r) arrayfun(@(z) db4_wavelet(z / sigma), r);

% Evaluar los kernels
K_morlet = morlet_kernel(R);
K_mexican = mexican_hat_kernel(R);
K_haar = haar_kernel(R);
K_db4 = db4_kernel(R);

% Graficar los kernels
figure;
subplot(2,2,1);
imagesc(x, x, K_morlet); axis square;
title('Kernel Wavelet - Morlet'); colorbar;

subplot(2,2,2);
imagesc(x, x, K_mexican); axis square;
title('Kernel Wavelet - Mexican Hat'); colorbar;

subplot(2,2,3);
imagesc(x, x, K_haar); axis square;
title('Kernel Wavelet - Haar'); colorbar;

subplot(2,2,4);
imagesc(x, x, K_db4); axis square;
title('Kernel Wavelet - Daubechies 4'); colorbar;

sgtitle('Visualización de Kernels Wavelet (r = ||x - y||)');
