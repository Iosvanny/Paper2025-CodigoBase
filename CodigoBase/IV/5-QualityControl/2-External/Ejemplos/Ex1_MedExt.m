%clc; clear; close all;

% M = abs(randn(1000, 20));
% 
load fisheriris.mat;
M=meas;
Y=species;

%[XTest,YTest,YPredicted]=knn(M,Y,3,8,80,"cosine");
[XTest,YTest,YPredicted]=svm_mc(M,Y,3,80,"rbf");


[precision_per_class, average_precision, recall_values, average_recall, f1_score, purity_value, entropy]=medidas_externas(YTest, YPredicted);
%metricas = reporte_metricas_clustering(YTest, YPredicted)

