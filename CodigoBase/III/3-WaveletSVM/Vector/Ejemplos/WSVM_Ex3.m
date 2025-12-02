clc; clear; close all;

load fisheriris.mat;
M=meas;
Y=species;

[XTest, YTest, YPredicted]=LS_WSVM_multiclase(M, Y, 50, "haar", 3, 3, 0.1);