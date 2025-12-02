function [W,H,res,it,t,Mreducida,terminos_eliminados,Mwav, Msig,tcf]=Etapa2(M,bow,metodologiaII,...
    rango_interno,metodonmf,metodotnmf,max_iteraciones,TimeShift,tolerance,...
    nivel_descomp_DM,wavelet_DM,threshold_frac_DM,freq_threshold_DM,nivel_descomp_FCD,wavelet_FCD,wavelet_NWMF,nivel_descomp_NWMF)
   %Esta función generaliza la Etapa2 (Reducción de Dimensión)

    %INPUTS
    % M = TFIDF
    % bow = Bag of Words
    % metodologiaII = Metodos utilizados para reducir la dimension 'NMF' 'NMTF' 'DM' 'DM-NMF' 'DM-NMTF' 'FCD-DM' 'FCD-DM-NMF' 'FCD-DM-NMTF' 'NWMF'
    % rango_interno = En caso de factorizacion
    % metodonmf = 'CNVX_NMF'  'NMF_Proyectiva' 'CNMF' 'Clásica'
    % metodotnmf = 'Ortogonal'
    % max_iteraciones = # máximo de iteraciones (factorización)
    % TimeShift = Exclusivamente para CNMF
    % tolerance = criterio de parada en la factorización (diferencia entre dos pasos consecutivos)
    % nivel_descomp_DM = Nivel de descomposición de la wavelet en el método Descomposición Multiescala (# natural>1)
    % wavelet_DM = 'db4' 'haar' 'db3'  'sym4' 'sym6' 'coif1' 'coif3'
    % threshold_frac_DM = >0
    % freq_threshold_DM = >0
    % nivel_descomp_FCD = Nivel de descomposición de la wavelet en el método Función Codificadora de Documentos (# natural>1)
    % wavelet_FCD = 'haar' 'db3' 'db4' 'sym4' 'sym6' 'coif1' 'coif3'
    % wavelet_NWMF = 'coif3' 'coif1' 'db4'  'coif3'  'haar' 'sym6' 'sym4' 'db3'
    % nivel_descomp_NWMF = Nivel de descomposición de la wavelet en el método NWMF (# natural>1)

    W=0; H=0; res=0; it=0; t=0; Mreducida=0; terminos_eliminados=0; Mwav=0; Msig=0; tcf=0;

    if metodologiaII=='NMF'
        [W,H,res,t,it]=eval_nmf(M, rango_interno, metodonmf, max_iteraciones, TimeShift,tolerance);
    elseif metodologiaII=='NMTF'
        [W,S,H,res,t,it]=eval_tnmf(M, rango_interno, metodotnmf, max_iteraciones,tolerance);
    elseif metodologiaII=='DM'
        [Mreducida, terminos_eliminados, error_relativo] = DescMultiesc(M, nivel_descomp_DM, wavelet_DM, threshold_frac_DM,freq_threshold_DM);
    elseif metodologiaII=='DM-NMF'
        [Mreducida, terminos_eliminados, error_relativo] = DescMultiesc(M, nivel_descomp_DM, wavelet_DM, threshold_frac_DM,freq_threshold_DM);
        [W,H,res,t,it]=eval_nmf(Mreducida, rango_interno, metodonmf, max_iteraciones, TimeShift,tolerance);
    elseif metodologiaII=='DM-NMTF'
        [Mreducida, terminos_eliminados, error_relativo] = DescMultiesc(M, nivel_descomp_DM, wavelet_DM, threshold_frac_DM,freq_threshold_DM);
        [W,S,H,res,t,it]=eval_tnmf(Mreducida, rango_interno, metodotnmf, max_iteraciones,tolerance);
    elseif metodologiaII=='FCD-DM'
        [Mwav,Msig,tcf]= FuncCodDoc(M, nivel_descomp_FCD,wavelet_FCD);
        [Mreducida, terminos_eliminados, error_relativo] = DescMultiesc(Msig, nivel_descomp_DM, wavelet_DM, threshold_frac_DM,freq_threshold_DM);
    elseif metodologiaII=='FCD-DM-NMF' 
        [Mwav,Msig,tcf]= FuncCodDoc(M, nivel_descomp_FCD,wavelet_FCD);
        [Mreducida, terminos_eliminados, error_relativo] = DescMultiesc(Msig, nivel_descomp_DM, wavelet_DM, threshold_frac_DM,freq_threshold_DM);
        [W,H,res,t,it]=eval_nmf(Mreducida, rango_interno, metodonmf, max_iteraciones, TimeShift,tolerance);
    elseif metodologiaII=='FCD-DM-NMTF' 
        [Mwav,Msig,tcf]= FuncCodDoc(M, nivel_descomp_FCD,wavelet_FCD);
        [Mreducida, terminos_eliminados, error_relativo] = DescMultiesc(Msig, nivel_descomp_DM, wavelet_DM, threshold_frac_DM,freq_threshold_DM);
        [W,S,H,res,t,it]=eval_tnmf(Mreducida, rango_interno, metodotnmf, max_iteraciones,tolerance);
    elseif metodologiaII=='NWMF'
        [W, H, Mwav, res, it] = nwmf(M, rango_interno, wavelet_NWMF, nivel_descomp_NWMF, max_iteraciones, tolerance);
    end
end