clc; clear; close all;

load fisheriris.mat;
M=meas;
Y=species;

[XTest,YTest,YPredicted]=eval_svm(M,Y,3,80,"rbf",4);