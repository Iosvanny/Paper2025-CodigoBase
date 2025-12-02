clc; clear; close all;

load fisheriris.mat;
M=meas;
Y=species;

[XTest, YTest, YPredicted,Ac]=eval_lswsvm(M', Y, 50, "haar", 3, 3.1, 0.1);