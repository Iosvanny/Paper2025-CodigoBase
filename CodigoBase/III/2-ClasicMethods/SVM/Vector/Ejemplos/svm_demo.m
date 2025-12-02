clc;close;clear;

load fisheriris
inds = ~strcmp(species,'setosa');
X = meas(inds,3:4);
y = species(inds);

%% Hard-Margin or Soft-Margin SVM with Linear Kernel
xx=[X(1:2:20,1) X(1:2:20,2);X(81:2:100,1) X(81:2:100,2)];
yy=[y(1:2:20);y(81:2:100)];

figure(1);
gscatter(xx(:,1),xx(:,2),yy)

% 'BoxConstraint' is the maximum penalty imposed on margin-violating observations. Larger values make svm closer to Harg-Margin svm
% linear is the default 'KernelFunction' but we can use 'gaussian' or 'rbf' and 'polynomial'
SVMModel = fitcsvm(xx,yy,'BoxConstraint',1,'KernelFunction','linear')

% show the support vectors
disp('support vectors are: ')
sv = SVMModel.SupportVectors

hold on
plot(sv(:,1),sv(:,2),'ko','MarkerSize',10)

% draw the decision boundary
w = SVMModel.Beta;
b = SVMModel.Bias;
X1 = linspace(min(xx(:,1)),max(xx(:,1)),100);
X2 = -(w(1)/w(2)*X1)-b/w(2);
plot(X1,X2,'-')

% draw Margin half-width
m = 1/sqrt(w(1)^2 + w(2)^2); 
X1margin_low = X1+w(1)*m^2;
X2margin_low = X2+w(2)*m^2;
X1margin_high = X1-w(1)*m^2;
X2margin_high = X2-w(2)*m^2;
plot(X1margin_high,X2margin_high,'b--')
plot(X1margin_low,X2margin_low,'r--')

legend('versicolor','virginica','Support Vector','Boundary Line','Location','best')
xlabel('X1')
ylabel('X2')

% predict class for a test data
disp('predicted class for point [4,2] is')
SVMModel.predict([4,2])

clear all;

%% Kernel Trick

r = sqrt(rand(20,1)); 
t = 2*pi*rand(20,1); 
data1 = [r.*cos(t), r.*sin(t)];

r2 = sqrt(3*rand(30,1)+1); 
t2 = 2*pi*rand(30,1);      
data2 = [r2.*cos(t2), r2.*sin(t2)]; 

data3 = [data1;data2];
theclass = ones(50,1);
theclass(1:20) = -1;

SVMModel = fitcsvm(data3,theclass,'KernelFunction','rbf','BoxConstraint',10,'ClassNames',[-1,1]);

[x1Grid,x2Grid] = meshgrid(min(data3(:,1)):0.05:max(data3(:,1)),min(data3(:,2)):0.05:max(data3(:,2)));
xGrid = [x1Grid(:),x2Grid(:)];
[~,scores] = predict(SVMModel,xGrid);

figure(2);
gscatter(data3(:,1),data3(:,2),theclass,'rb','o');
hold on
plot(data3(SVMModel.IsSupportVector,1),data3(SVMModel.IsSupportVector,2),'ko','MarkerSize',10);
contour(x1Grid,x2Grid,reshape(scores(:,2),size(x1Grid)),[0 0],'k');
legend('class 1','class 2','Support Vectors','Decision Boundary','location','best');
axis([-2.5 2.5 -2.5 2.5])
xlabel('X1')
ylabel('X2')
title('RBF or Gaussian Kernel')

disp('predicted class for point [0,0] is')
SVMModel.predict([0,0])



