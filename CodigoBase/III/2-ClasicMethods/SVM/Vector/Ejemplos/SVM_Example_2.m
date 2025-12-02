clc; clear; close all;

load fisheriris.mat;
M=meas;
Y=species;

[XTest,YTest,YPredicted]=svm_mc(M,Y,3,80,"rbf");