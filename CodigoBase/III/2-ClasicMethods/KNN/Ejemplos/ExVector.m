clc; clear; close all;

M = abs(randn(1000, 20));

load fisheriris.mat;
M=meas;
Y=species;
[XTest,YTest,YPredicted]=eval_knn(M,Y,3,5,90,"chebychev");

