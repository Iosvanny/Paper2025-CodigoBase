clc; clear; close all;

% M = abs(randn(1000, 20));
% 
load fisheriris.mat;
M=meas;
Y=species;

%[XTest,YTest,YPredicted]=knn(M,Y,3,8,90,"cosine");
[XTest,YTest,YPredicted]=svm_mc(M,Y,3,50,"rbf");
%[XTest,YTest,YPredicted] = LS_WSVM_multiclase(M, Y, 90, "db4", 3, 2, 2)

cluster_doc=clusterYPred(YPredicted);
labels_index=make_YPred_from_agrup(cluster_doc);
%XTest'

%[m,n]=size(XTest')

% [OS,SI]=medidas_internas(cluster_doc, XTest');
% OS

%rng('default')  % For reproducibility
%X = [randn(10,2)+1;randn(10,2)-1;randn(10,2)-2;randn(10,2)+2]';
% 
%[XTest,clust] = knn(X,Y,3,8,90,"cosine");
%clust=make_agrup_from_YPred(clust)

% 
[Overall_Similarity,Silhouette_Index]=medidas_internas(cluster_doc,XTest')


%medidas_externas(cluster_doc, XTest)