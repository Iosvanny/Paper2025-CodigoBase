diary('pipeline.txt')
clear;clc
datetime

tic
fprintf('Pipeline')

%I-Preprocesamiento y Representacion del Corpus (TFIDF)
fprintf('I- Preprocesamiento y Representacion del Corpus (TFIDF)\n\n')
%......................................................................................
%INPUTS
tipo_de_representacion= "vectorial"; %"vectorial" "L2"

%Vectorial (comun)
direccion_stopwords ="Predeterminadas"; %"Predeterminadas"  "Path"
estructura_docs="csv"; %"sueltos" "csv"
    direccion_docs='C:\Users\iosva\OneDrive\Documents\Estudiar\Maestría Edición XIV-Matemática Numérica\Tesis\Tesis\Programa\Experimentacion\2025\Corpus 1\Corpus1_TCM.csv'; %"Path"
    columna_textos=2;
    columna_labels=3;
gen_wordcloud="si"; %"si" "no"
tf='raw'; %  'binary' 'log' 'raw'
idf='normal'; %  'unary' 'smooth' 'max' 'normal'

% L2
orden_spline=0;
tipo_nudo="uniforme"; %"uniforme" "abierto"
graficar_docs_L2='no'; %"si" "no"
numgraf_docs_L2=6;
%...............................................................................................................................
%EJECUCION
[Representacion,M,bow,Y,m,n]=Etapa1(tipo_de_representacion, direccion_stopwords,estructura_docs ,...
    direccion_docs, columna_textos, columna_labels, gen_wordcloud,tf,idf,orden_spline,tipo_nudo,graficar_docs_L2,numgraf_docs_L2);


%===================================================================
%II-Reduccion de la dimension (NMF/TNMF)
%
fprintf('II- Iniciando Reduccion de la dimension (NMF/TNMF)\n\n')

metodologiaII= 'none'; % 'none' 'NMF' 'NMTF' 'DM' 'DM-NMF' 'DM-NMTF' 'FCD-DM' 'FCD-DM-NMF' 'FCD-DM-NMTF' 'NWMF'
%......................................................................................
%INPUTS

%NMF
rango_interno= 7;
metodonmf='Clásica'; %'CNVX_NMF'  'NMF_Proyectiva' 'CNMF' 'Clásica'
metodotnmf= 'Ortogonal';
    %NWMF
    nivel_descomp_NWMF=0;
    wavelet_NWMF=0;%'coif3' 'coif1' 'db4'  'coif3'  'haar' 'sym6' 'sym4' 'db3'
max_iteraciones= 500;
TimeShift=10;
tolerance=1e-8;

%DM
nivel_descomp_DM=0;
wavelet_DM=0;%'db4' 'haar' 'db3'  'sym4' 'sym6' 'coif1' 'coif3'
threshold_frac_DM=1;
freq_threshold_DM=1;

%FCD
nivel_descomp_FCD=0;
wavelet_FCD=0;%'haar' 'db3' 'db4' 'sym4' 'sym6' 'coif1' 'coif3'

%......................................................................................
%EJECUCION

[W,H,res,it,t,Mreducida,terminos_eliminados,Mwav, Msig,tcf]=Etapa2(M,bow,metodologiaII,...
    rango_interno,metodonmf,metodotnmf,max_iteraciones,TimeShift,tolerance,...
    nivel_descomp_DM,wavelet_DM,threshold_frac_DM,freq_threshold_DM,nivel_descomp_FCD,wavelet_FCD,wavelet_NWMF,nivel_descomp_NWMF);

fprintf('\n\n')

%===================================================================
%III-Clasificacion/Agrupamiento (NMF)

fprintf('III- Clasificacion/Agrupamiento (NMF)\n\n')

%......................................................................................
%INPUTS

%Representacion (desde EtapaI)
% bow (desde EtapaI)
% Y (desde EtapaI)

metodologiaIII = 'SVM'; %'NMF' 'KNN' 'SVM' 'WSVM'
if strcmpi(metodologiaII,'none') | strcmpi(metodologiaII,'DM') | strcmpi(metodologiaII,'FCD-DM')
    W=0;H=0;
end
% else W y H se tienen de la factorizacion

%KNN
clases_KNN = 7; % c>0
k_KNN = 3; %k>0
percent_test_KNN = 60; 
metric_KNN = 'cosine'; %'cosine' 'euclidean''cityblock' 'chebychev'

%SVM
clases_SVM=6; %c>0 
percent_test_SVM=40; 
kernel_SVM='linear'; %'linear' 'rbf' 'polynomial'

%WSVM
clases_WSVM=3; %c>0 
percent_test_WSVM=60;
wavelet_type_WSVM='haar';  %'haar' 'sym4' 'morlet'  'coif1' 'db4' 'coif3' 'mexican_hat'
sigma_WSVM=0.1; %(0.1<s<5)
gamma_WSVM=0.01; %{0.01,0.1,1,10,100,1000,...}

%......................................................................................
%EJECUCION

[XTest,YTest,YPredicted,cluster_term,cluster_doc, tiempo]=Etapa3(Representacion,M,bow,Y,metodologiaIII,...
    W,H,clases_KNN,k_KNN,percent_test_KNN,metric_KNN, clases_SVM, percent_test_SVM,kernel_SVM,clases_WSVM, percent_test_WSVM,...
    wavelet_type_WSVM,sigma_WSVM,gamma_WSVM);
fprintf('\n\n')

%===================================================================
%IV-Evaluacion de la calidad (ALL)

fprintf('IV- Evaluacion de la calidad (ALL)\n\n')

%......................................................................................
%INPUTS

% XTest = de Etapa 2
% YTest = de Etapa 2
% YPredicted = de Etapa 2
% cluster_doc = de Etapa 2

matriz_de_confusion='si';%'si' o 'no'
supervisado='si'; %'si' o 'no'
dimension_visualizacion=2;

%......................................................................................
%EJECUCION

[accuracy_value, precision_per_class, average_precision,recall_per_class, average_recall, f1_score, ...
entropy_value, YPredictedN, weighted_precision, weighted_recall,weighted_f1_score,OS,...
Silhouette_Index]=Etapa4(XTest,YTest, YPredicted, cluster_doc,matriz_de_confusion, supervisado,dimension_visualizacion);

tiempo_total=toc

diary off