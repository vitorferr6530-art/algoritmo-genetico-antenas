% AED - Algoritmo Genetico para Posicionamento de Antenas
% Grupo: Tiago, Felipe e Vitor Ferreira
% Compatibilidade: MATLAB basico / GNU Octave (sem toolbox de otimizacao)

clear; clc; close all;

% -------------------- PARAMETROS DO PROBLEMA --------------------
AREA_TOTAL = 200;                 % km^2
L = sqrt(AREA_TOTAL);             % lado do quadrado (km)
RAIO = 10;                        % raio de cobertura (km)
MAX_ANTENAS = 5;

% Parametros do Algoritmo Genetico
TAM_POP = 40;
GERACOES = 60;
TAXA_CRUZAMENTO = 0.85;
TAXA_MUTACAO = 0.08;              % probabilidade por gene
DESVIO_MUTACAO = 0.08 * L;         % intensidade da mutacao nas coordenadas
PENALIDADE_ANTENA = 0.015;        % 1,5 ponto percentual por antena
NUM_EXECUCOES = 10;

% Grade usada para estimar a area coberta. Quanto maior, mais preciso
% (e mais lento) sera o calculo. 101 inclui centro e bordas.
N_GRADE = 101;
[xg, yg] = meshgrid(linspace(0, L, N_GRADE), linspace(0, L, N_GRADE));
pontosX = xg(:);
pontosY = yg(:);

fprintf('AED - Posicionamento de Antenas por Algoritmo Genetico\n');
fprintf('Regiao: %.2f x %.2f km | Area: %.2f km^2\n', L, L, AREA_TOTAL);
fprintf('Iniciando %d execucoes...\n\n', NUM_EXECUCOES);

% Cada individuo possui 15 genes de posicao (x1,y1,...,x5,y5)
% e 5 genes binarios que indicam se cada antena esta ativa.
numGenes = 3 * MAX_ANTENAS;
melhorFitnessExec = zeros(NUM_EXECUCOES, 1);
melhorCoberturaExec = zeros(NUM_EXECUCOES, 1);
numAntenasExec = zeros(NUM_EXECUCOES, 1);
melhoresIndividuos = zeros(NUM_EXECUCOES, numGenes);

historicoMelhor = zeros(GERACOES, NUM_EXECUCOES);

% -------------------- DEZ EXECUCOES INDEPENDENTES --------------------
for execucao = 1:NUM_EXECUCOES
    % Populacao: colunas 1:10 = coordenadas; colunas 11:15 = ativacao
    populacao = zeros(TAM_POP, numGenes);
    populacao(:, 1:2*MAX_ANTENAS) = L * rand(TAM_POP, 2*MAX_ANTENAS);
    populacao(:, 2*MAX_ANTENAS+1:end) = double(rand(TAM_POP, MAX_ANTENAS) > 0.35);

    % Individuo de referencia: uma antena no centro geometrico.
    % A geometria indica que essa antena pode cobrir todo o quadrado.
    populacao(1,:) = 0;
    populacao(1,1) = L/2;
    populacao(1,2) = L/2;
    populacao(1,2*MAX_ANTENAS+1) = 1;

    % Garante pelo menos uma antena ativa em cada individuo
    for i = 1:TAM_POP
        if sum(populacao(i, 2*MAX_ANTENAS+1:end)) == 0
            populacao(i, 2*MAX_ANTENAS + randi(MAX_ANTENAS)) = 1;
        end
    end

    melhorDaExecucao = -Inf;
    melhorIndividuo = populacao(1, :);

    for geracao = 1:GERACOES
        fitness = zeros(TAM_POP, 1);
        coberturas = zeros(TAM_POP, 1);
        quantidades = zeros(TAM_POP, 1);

        for i = 1:TAM_POP
            ind = populacao(i,:);
            ativacao = ind(2*MAX_ANTENAS+1:end) >= 0.5;
            quantidades(i) = sum(ativacao);
            coberto = false(size(pontosX));
            for k = 1:MAX_ANTENAS
                if ativacao(k)
                    cx = ind(2*k-1); cy = ind(2*k);
                    coberto = coberto | ((pontosX-cx).^2 + (pontosY-cy).^2 <= RAIO^2);
                end
            end
            coberturas(i) = sum(coberto) / numel(coberto);
            if quantidades(i) == 0
                fitness(i) = -1;
            else
                fitness(i) = coberturas(i) - PENALIDADE_ANTENA * quantidades(i);
            end
        end

        [melhorAtual, idxMelhor] = max(fitness);
        if melhorAtual > melhorDaExecucao
            melhorDaExecucao = melhorAtual;
            melhorIndividuo = populacao(idxMelhor, :);
        end
        historicoMelhor(geracao, execucao) = melhorDaExecucao;

        % Elitismo: o melhor individuo passa para a proxima geracao
        novaPopulacao = zeros(size(populacao));
        novaPopulacao(1,:) = populacao(idxMelhor,:);

        % Selecao por torneio, cruzamento e mutacao
        indiceNovo = 2;
        while indiceNovo <= TAM_POP
            candidatos = randi(TAM_POP, [1 3]);
            [~, melhorLocal] = max(fitness(candidatos));
            pai1 = populacao(candidatos(melhorLocal),:);
            candidatos = randi(TAM_POP, [1 3]);
            [~, melhorLocal] = max(fitness(candidatos));
            pai2 = populacao(candidatos(melhorLocal),:);

            filho1 = pai1;
            filho2 = pai2;

            if rand < TAXA_CRUZAMENTO
                % Cruzamento aritmetico nas coordenadas
                alfa = rand;
                filho1(1:2*MAX_ANTENAS) = alfa*pai1(1:2*MAX_ANTENAS) + ...
                    (1-alfa)*pai2(1:2*MAX_ANTENAS);
                filho2(1:2*MAX_ANTENAS) = alfa*pai2(1:2*MAX_ANTENAS) + ...
                    (1-alfa)*pai1(1:2*MAX_ANTENAS);

                % Cruzamento uniforme nos genes binarios de ativacao
                mascara = rand(1, MAX_ANTENAS) > 0.5;
                ativ1 = pai1(2*MAX_ANTENAS+1:end);
                ativ2 = pai2(2*MAX_ANTENAS+1:end);
                temp = ativ1(mascara);
                ativ1(mascara) = ativ2(mascara);
                ativ2(mascara) = temp;
                filho1(2*MAX_ANTENAS+1:end) = ativ1;
                filho2(2*MAX_ANTENAS+1:end) = ativ2;
            end

            % Mutacao do filho 1
            for g = 1:2*MAX_ANTENAS
                if rand < TAXA_MUTACAO
                    filho1(g) = min(max(filho1(g) + randn*DESVIO_MUTACAO, 0), L);
                end
            end
            for g = 2*MAX_ANTENAS+1:3*MAX_ANTENAS
                if rand < TAXA_MUTACAO, filho1(g) = 1 - filho1(g); end
            end
            if sum(filho1(2*MAX_ANTENAS+1:end) >= 0.5) == 0
                filho1(2*MAX_ANTENAS+randi(MAX_ANTENAS)) = 1;
            end

            % Mutacao do filho 2
            for g = 1:2*MAX_ANTENAS
                if rand < TAXA_MUTACAO
                    filho2(g) = min(max(filho2(g) + randn*DESVIO_MUTACAO, 0), L);
                end
            end
            for g = 2*MAX_ANTENAS+1:3*MAX_ANTENAS
                if rand < TAXA_MUTACAO, filho2(g) = 1 - filho2(g); end
            end
            if sum(filho2(2*MAX_ANTENAS+1:end) >= 0.5) == 0
                filho2(2*MAX_ANTENAS+randi(MAX_ANTENAS)) = 1;
            end

            novaPopulacao(indiceNovo,:) = filho1;
            if indiceNovo + 1 <= TAM_POP
                novaPopulacao(indiceNovo+1,:) = filho2;
            end
            indiceNovo = indiceNovo + 2;
        end
        populacao = novaPopulacao;
    end

    ind = melhorIndividuo;
    ativacao = ind(2*MAX_ANTENAS+1:end) >= 0.5;
    numAntenasExec(execucao) = sum(ativacao);
    coberto = false(size(pontosX));
    for k = 1:MAX_ANTENAS
        if ativacao(k)
            cx = ind(2*k-1); cy = ind(2*k);
            coberto = coberto | ((pontosX-cx).^2 + (pontosY-cy).^2 <= RAIO^2);
        end
    end
    melhorCoberturaExec(execucao) = sum(coberto) / numel(coberto);
    melhorFitnessExec(execucao) = melhorCoberturaExec(execucao) - ...
        PENALIDADE_ANTENA * numAntenasExec(execucao);
    melhoresIndividuos(execucao,:) = melhorIndividuo;

    fprintf('Execucao %2d: cobertura = %6.2f%% | area = %6.2f km^2 | antenas = %d | fitness = %.4f\n', ...
        execucao, 100*melhorCoberturaExec(execucao), ...
        AREA_TOTAL*melhorCoberturaExec(execucao), numAntenasExec(execucao), ...
        melhorFitnessExec(execucao));
end

% -------------------- RESUMO ESTATISTICO --------------------
[melhorFitness, melhorExec] = max(melhorFitnessExec);
solucao = melhoresIndividuos(melhorExec,:);
melhorCobertura = melhorCoberturaExec(melhorExec);
melhorQuantidade = numAntenasExec(melhorExec);

fprintf('\n========== RESUMO DAS 10 EXECUCOES ==========\n');
fprintf('Melhor execucao: %d\n', melhorExec);
fprintf('Cobertura: %.2f%% (%.2f km^2 de %.2f km^2)\n', ...
    100*melhorCobertura, AREA_TOTAL*melhorCobertura, AREA_TOTAL);
fprintf('Antenas utilizadas: %d\n', melhorQuantidade);
fprintf('Fitness: %.4f\n', melhorFitness);
fprintf('Media de cobertura: %.2f%%\n', 100*mean(melhorCoberturaExec));
fprintf('Desvio padrao da cobertura: %.2f pontos percentuais\n', ...
    100*std(melhorCoberturaExec));
fprintf('Media de antenas utilizadas: %.2f\n', mean(numAntenasExec));

% -------------------- GRAFICO DA MELHOR SOLUCAO --------------------
figure(1);
clf;
hold on;
axis equal;
xlim([0 L]); ylim([0 L]);
grid on;
box on;
title('Melhor posicionamento encontrado');
xlabel('X (km)'); ylabel('Y (km)');
theta = linspace(0, 2*pi, 361);
for a = 1:MAX_ANTENAS
    if solucao(2*MAX_ANTENAS+a) >= 0.5
        cx = solucao(2*a-1);
        cy = solucao(2*a);
        plot(cx + RAIO*cos(theta), cy + RAIO*sin(theta), ...
            'b--', 'LineWidth', 1.5);
        plot(cx, cy, 'r^', 'MarkerFaceColor', 'r', 'MarkerSize', 8);
        text(cx, cy, sprintf('  A%d', a), 'FontWeight', 'bold');
    end
end
plot([0 L L 0 0], [0 0 L L 0], 'k-', 'LineWidth', 2);
xlim([0 L]); ylim([0 L]);
title(sprintf('Melhor solucao: %.2f%% de cobertura com %d antena(s)', ...
    100*melhorCobertura, melhorQuantidade));
legend('Cobertura (raio de 10 km)', 'Antena', 'Limite da regiao', ...
    'Location', 'northeast');
hold off;

% -------------------- GRAFICO DA EVOLUCAO DO FITNESS --------------------
figure(2);
clf;
plot(1:GERACOES, mean(historicoMelhor, 2), 'LineWidth', 2);
grid on;
xlabel('Geracao'); ylabel('Fitness medio da melhor solucao');
title('Evolucao media do fitness nas 10 execucoes');

% -------------------- GRAFICO DAS DEZ EXECUCOES --------------------
figure(3);
clf;
bar(1:NUM_EXECUCOES, 100*melhorCoberturaExec);
grid on;
xlabel('Execucao'); ylabel('Cobertura (%)');
title('Comparacao da cobertura nas 10 execucoes');
ylim([max(0, 100*min(melhorCoberturaExec)-0.2), 100.05]);

