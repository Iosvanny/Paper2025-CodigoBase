A=rand(3,5) 

splines=BSpline(A,2,"uniforme")

modelo=Modelo_L2(A,splines)
class(modelo{1})
class(modelo)
x = linspace(1, 3, 10);
y1=modelo{1}(x);
y4=modelo{4}(x);
dim=size(modelo,2);

% size(x)
% size(y1)
% figure;grid on;hold on;
% plot(x,y1,'DisplayName', 'Doc1');
% plot(x,y4,'DisplayName', 'Doc4');
% title('Funciones base B-spline');
% xlabel('x'); ylabel('Valor del spline');
% legend show;

% spline_base = splines;
% 
% % Crear una malla de puntos en el dominio del spline
% x = linspace(min(spline_base.knots), max(spline_base.knots), 200);
% 
% % Crear una figura
% figure; hold on; grid on;
% colors = lines(dim);  % colores para cada dimensión
% 
% % Evaluar cada función base individualmente
% for i = 1:dim
% 
%     % Crear spline para esta dimensión
%     doc_i = modelo{i};
% 
%     % Evaluar y graficar
%     y = doc_i(x);
%     plot(x, y, 'DisplayName', ['Documento', num2str(i)], 'Color', colors(i,:));
% end
% 
% title('Documentos en L2');
% xlabel('x'); ylabel('y');
% legend show;

graph_documentsL2(modelo,splines,10)