% --- Dominio y función original ---
range = linspace(0, 10, 10);  % malla de entrenamiento y evaluación
[X1, X2] = meshgrid(range, range);
X = [X1(:), X2(:)];

% Función objetivo: gaussiana suave y positiva
f = @(x1, x2) exp(-((x1 - 15).^2 + (x2 - 15).^2)/25);
F_true = f(X(:,1), X(:,2));

% --- Parámetros kernel ---
sigma = 2;
kernels = {'haar', 'db4', 'sym4'};
Z = cell(1,3);  % Aproximaciones

% --- Aproximar con cada kernel ---
for k = 1:3
    kernel_type = kernels{k};
    Zk = zeros(size(X,1),1);
    for i = 1:size(X,1)
        xi = X(i,:);
        for j = 1:size(X,1)
            Zk(i) = Zk(i) + F_true(j) * wavelet_kernel(xi, X(j,:), sigma, kernel_type);
        end
    end
    Z{k} = reshape(Zk, size(X1));
end

% --- Graficar resultados ---
figure;

% Verdadera
subplot(2,2,1);
surf(X1, X2, reshape(F_true, size(X1)), 'EdgeColor', 'none');
title('Función original'); view(30, 40);
xlabel('x_1'); ylabel('x_2'); zlabel('f(x)'); colormap turbo; colorbar;

% Aproximaciones
for k = 1:3
    subplot(2,2,k+1);
    surf(X1, X2, Z{k}, 'EdgeColor', 'none');
    title(['Aproximación con ', upper(kernels{k}), ' kernel']);
    xlabel('x_1'); ylabel('x_2'); zlabel('\hat{f}(x)');
    view(30, 40); colormap turbo; colorbar;
end

sgtitle('Aproximación de función 2D con kernels Haar, Daubechies y Symlet');


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% E_haar = abs(Z_real - Z_haar);
% E_db4 = abs(Z_real - Z_db4);
% E_sym4 = abs(Z_real - Z_sym4);
% 
% function plot_error_surface(x1_grid, x2_grid, E, kernel_name)
%     figure;
%     surf(x1_grid, x2_grid, E, 'EdgeColor', 'none');
%     title(['Error absoluto |f(x) - \hat{f}(x)| - ', kernel_name]);
%     xlabel('x_1'); ylabel('x_2'); zlabel('Error');
%     view(30, 40);
%     colormap hot; colorbar;
%     axis tight;
% end
% 
% plot_error_surface(x1_grid, x2_grid, E_haar, 'Haar');
% plot_error_surface(x1_grid, x2_grid, E_db4, 'Daubechies 4');
% plot_error_surface(x1_grid, x2_grid, E_sym4, 'Symlet 4');
