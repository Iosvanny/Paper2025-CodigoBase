function d = l2_distance(f, g, a, b)
    %Esta función calcula la distancia, definida en L2, entre dos funciones 
    
    %INPUT
    %.f = 1ra función
    %.g = 2da función 
    %.a = extremo inferior
    %.b = extremo superior

    epsilon = 1e-6;
    N_eval=min(500,2*(b-a));
    x = linspace(a + epsilon, b - epsilon, N_eval);
    integrand = (f(x) - g(x)).^2;
    d = sqrt(trapz(x,integrand));
end
