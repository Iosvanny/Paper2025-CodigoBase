clc; clear;
diary('Ex2_MedExt.txt')
datetime

true_labels = {'setosa'; 'setosa'; 'setosa'; ...
               'versicolor'; 'versicolor'; 'versicolor'; ...
               'virginica'; 'virginica'; 'virginica'}

predicted_labels = {'setosa'; 'setosa'; 'setosa'; ...
                    'versicolor'; 'versicolor'; 'versicolor'; ...
                    'versicolor'; 'versicolor'; 'versicolor'};

class(true_labels)
class(predicted_labels)
%[precision_per_class, average_precision, recall_values, average_recall, f1_score, purity_value] = clustering_metrics(true_labels, predicted_labels)
[precision_per_class, average_precision, recall_values, average_recall, f1_score, purity_value, entropy]=medidas_externas(true_labels, predicted_labels);
% figure('Name','Matriz de Confusión','NumberTitle','off');
% confusionchart(true_labels, predicted_labels);
% drawnow;
diary off 