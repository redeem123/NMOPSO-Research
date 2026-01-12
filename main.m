clc; close all; clearvars -except batchOptions variantCatalog researchGoal;

researchGoal = 'Minimize the four NMOPSO objectives (path, threat, altitude, smoothness).';

if ~exist('batchOptions','var') || ~isstruct(batchOptions)
    batchOptions = struct();
end

if ~isfield(batchOptions,'numRuns') || isempty(batchOptions.numRuns)
    batchOptions.numRuns = 20;             % Requirement: average over 20 stochastic runs
end
if ~isfield(batchOptions,'parallel') || isempty(batchOptions.parallel)
    batchOptions.parallel = true;            % Enable parfor-based evaluation
end
if ~isfield(batchOptions,'verboseRuns') || isempty(batchOptions.verboseRuns)
    batchOptions.verboseRuns = false;       % Suppress per-run logs for batch mode
end
if ~isfield(batchOptions,'visualize') || isempty(batchOptions.visualize)
    batchOptions.visualize = true;         % Disable heavy plotting during benchmarking
end
if ~isfield(batchOptions,'visualVariantKey') || isempty(batchOptions.visualVariantKey)
    batchOptions.visualVariantKey = 'asonmopso'; % Which variant to visualize if enabled
end
if ~isfield(batchOptions,'saveResults') || isempty(batchOptions.saveResults)
    batchOptions.saveResults = true;
end

if ~exist('variantCatalog','var') || isempty(variantCatalog)
    variantCatalog = [
        struct('name','baseline', ...
               'variantKey','baseline', ...
               'description','Original NMOPSO configuration with random initialisation'), ...
        struct('name','asonmopso', ...
               'variantKey','asonmopso', ...
               'description','Sobol-opposition initialisation + adaptive PSO + differential learning')
    ];
end

summary = runBatchNMOPSO(variantCatalog, batchOptions, researchGoal);

function summary = runBatchNMOPSO(variantCatalog, options, researchGoal)

    if nargin < 2 || isempty(options)
        options = struct();
    end

    if nargin < 3
        researchGoal = 'Minimize NMOPSO objectives';
    end

    options = applyBatchDefaults(options);
    numVariants = numel(variantCatalog);
    numRuns = options.numRuns;
    totalTasks = numVariants * numRuns;
    linearResults = cell(totalTasks, 1);

    useParfor = options.parallel && totalTasks > 1;
    if useParfor
        pool = gcp('nocreate');
        if isempty(pool)
            backends = {'Processes','local','threads'};
            started = false;
            for b = 1:numel(backends)
                try
                    parpool(backends{b});
                    started = true;
                    break;
                catch
                    % try next option
                end
            end
            if ~started
                warning('Parallel pool unavailable; falling back to serial execution.');
                useParfor = false;
            end
        end
    end

    if useParfor
        parfor taskIdx = 1:totalTasks
            [variantIdx, runIdx] = ind2sub([numVariants, numRuns], taskIdx);
            linearResults{taskIdx} = executeSingleRun(variantCatalog(variantIdx), variantIdx, runIdx, options);
        end
    else
        for taskIdx = 1:totalTasks
            [variantIdx, runIdx] = ind2sub([numVariants, numRuns], taskIdx);
            linearResults{taskIdx} = executeSingleRun(variantCatalog(variantIdx), variantIdx, runIdx, options);
        end
    end

    resultsCell = cell(numVariants, numRuns);
    for taskIdx = 1:totalTasks
        [variantIdx, runIdx] = ind2sub([numVariants, numRuns], taskIdx);
        resultsCell{variantIdx, runIdx} = linearResults{taskIdx};
    end

    summary = aggregateBatchSummary(resultsCell, variantCatalog, options, researchGoal);
    options.effectiveParallel = useParfor;

    if options.saveResults && ~isempty(options.saveFile)
        try
            save(options.saveFile, 'summary', 'variantCatalog', 'researchGoal', 'options');
        catch batchSaveErr
            warning('Failed to save research summary: %s', batchSaveErr.message);
        end
    end

    displayBatchSummary(summary, researchGoal, options);
    plotVariantComparison(summary, options);

end

function options = applyBatchDefaults(options)

    defaults.numRuns = 20;
    defaults.parallel = true;
    defaults.verboseRuns = false;
    defaults.visualize = false;
    defaults.visualVariantKey = '';
    defaults.saveResults = false;
    defaults.saveFile = fullfile(pwd, 'nmopso_batch_results.mat');
    defaults.baseSeed = 11;
    defaults.storeHistory = true;
    defaults.overrideIterations = [];
    defaults.overridePopulation = [];

    fields = fieldnames(defaults);
    for i = 1:numel(fields)
        name = fields{i};
        if ~isfield(options, name) || isempty(options.(name))
            options.(name) = defaults.(name);
        end
    end

end

function result = executeSingleRun(variantInfo, variantIdx, runIdx, options)

    config.variantKey = variantInfo.variantKey;
    config.visualize = options.visualize && strcmpi(variantInfo.variantKey, options.visualVariantKey) && runIdx == 1;
    config.verbose = options.verboseRuns;
    config.storeHistory = options.storeHistory;
    config.rngSeed = options.baseSeed + 1000 * (variantIdx - 1) + runIdx;

    if ~isempty(options.overrideIterations)
        config.maxIterations = options.overrideIterations;
    end

    if ~isempty(options.overridePopulation)
        config.populationSize = options.overridePopulation;
    end

    result = NMOPSO(config);
    result.metadata.variantName = variantInfo.name;
    result.metadata.variantDescription = variantInfo.description;
    result.metadata.variantKey = variantInfo.variantKey;
    result.metadata.runIdx = runIdx;

end

function summary = aggregateBatchSummary(resultsCell, variantCatalog, options, researchGoal)

    numVariants = numel(variantCatalog);
    numRuns = size(resultsCell, 2);
    summary = repmat(struct(), numVariants, 1);

    for v = 1:numVariants
        bestCosts = zeros(numRuns, 4);
        runtimes = zeros(numRuns, 1);

        for r = 1:numRuns
            runResult = resultsCell{v, r};
            if isempty(runResult)
                continue;
            end
            bestCosts(r, :) = runResult.bestCost(:)';
            runtimes(r) = runResult.runtime;
        end

        summary(v).name = variantCatalog(v).name;
        summary(v).description = variantCatalog(v).description;
        summary(v).variantKey = variantCatalog(v).variantKey;
        summary(v).meanBestCost = mean(bestCosts, 1, 'omitnan');
        summary(v).stdBestCost = std(bestCosts, 0, 1, 'omitnan');
        summary(v).allBestCost = bestCosts;
        summary(v).meanRuntime = mean(runtimes, 'omitnan');
        summary(v).runs = resultsCell(v, :);
        summary(v).researchGoal = researchGoal;
        summary(v).numRuns = numRuns;
        
        hypervolumes = zeros(numRuns, 1);
        for r = 1:numRuns
            runResult = resultsCell{v, r};
            if ~isempty(runResult) && isfield(runResult.finalMetrics, 'Hypervolume')
                hypervolumes(r) = runResult.finalMetrics.Hypervolume;
            end
        end
        summary(v).meanHV = mean(hypervolumes, 'omitnan');
        summary(v).stdHV = std(hypervolumes, 0, 'omitnan');
    end

    summary = summary(:);

end

function displayBatchSummary(summary, researchGoal, options)

    if isempty(summary)
        disp('No runs were executed.');
        return;
    end

    effectiveParallel = options.parallel;
    if isfield(options, 'effectiveParallel')
        effectiveParallel = options.effectiveParallel;
    end

    fprintf('\n=== Research Goal ===\n%s\n', researchGoal);
    fprintf('Runs per variant: %d (parallel=%d)\n', options.numRuns, effectiveParallel);
    fprintf('\n%-15s | %-12s | %-12s | %-12s | %-12s | %-15s | %-10s\n', ...
            'Variant', 'F1', 'F2', 'F3', 'F4', 'HV (Ref=1.2)', 'Time');
    fprintf(repmat('-', 1, 100));
    fprintf('\n');

    bestScore = inf;
    bestIdx = 1;

    for idx = 1:numel(summary)
        m = summary(idx).meanBestCost;
        s = summary(idx).stdBestCost;
        fprintf('%-15s | %6.4f | %6.4f | %6.4f | %6.4f | %6.4f+/-%.4f | %8.2fs\n', ...
                summary(idx).name, m(1), m(2), m(3), m(4), summary(idx).meanHV, summary(idx).stdHV, summary(idx).meanRuntime);
        compositeScore = sum(m);
        if compositeScore < bestScore
            bestScore = compositeScore;
            bestIdx = idx;
        end
    end

    fprintf('\nBest variant (by sum of means): %s\n', summary(bestIdx).name);

end

function plotVariantComparison(summary, options)

    if isempty(summary) || ~isfield(options, 'visualize') || ~options.visualize
        return;
    end

    variantCount = numel(summary);
    if variantCount < 2
        return;
    end

    model = CreateModel(false);
    model.plotEnabled = true;

    figure(99);
    clf;
    PlotModel(model);
    hold on;

    cmap = lines(variantCount);
    plotted = false;

    for v = 1:variantCount
        runs = summary(v).runs;
        bestRun = [];
        for r = 1:numel(runs)
            if ~isempty(runs{r}) && isfield(runs{r}, 'bestPosition') && ~isempty(runs{r}.bestPosition)
                bestRun = runs{r};
                break;
            end
        end
        if isempty(bestRun)
            continue;
        end
        plotSingleVariantPath(bestRun.bestPosition, model, cmap(v, :), summary(v).name);
        plotted = true;
    end

    if ~plotted
        close(gcf);
        return;
    end

    plotStartAndGoalMarkers(model);
    title('NMOPSO variant path comparison');
    legend('Location', 'bestoutside');
    view(135, 35);

end

function plotSingleVariantPath(sol, model, colorValue, labelValue)

    smooth = 1;
    xyzp = buildSmoothedTrajectory(sol, model, smooth);
    plot3(xyzp(1,:), xyzp(2,:), xyzp(3,:), 'LineWidth', 2, ...
          'Color', colorValue, 'DisplayName', labelValue);

end

function xyzp = buildSmoothedTrajectory(sol, model, smooth)

    xs = model.start(1);
    ys = model.start(2);
    zs = model.start(3);

    xf = model.end(1);
    yf = model.end(2);
    zf = model.end(3);

    x_all = [xs sol.x xf];
    y_all = [ys sol.y yf];
    z_all = [zs sol.z zf];

    N = numel(x_all);
    for i = 1:N
        row = saturateIndex(y_all(i), size(model.H, 1));
        col = saturateIndex(x_all(i), size(model.H, 2));
        z_all(i) = z_all(i) + model.H(row, col);
    end

    xyz = [x_all; y_all; z_all];
    [ndim, npts] = size(xyz);
    xyzp = zeros(size(xyz));

    t = 1:npts;
    for k = 1:ndim
        xyzp(k,:) = ppval(csaps(t, xyz(k,:), smooth), t);
    end

end

function idx = saturateIndex(val, upperBound)
    idx = min(max(1, round(val)), upperBound);
end

function plotStartAndGoalMarkers(model)

    startRow = saturateIndex(model.start(2), size(model.H, 1));
    startCol = saturateIndex(model.start(1), size(model.H, 2));
    goalRow  = saturateIndex(model.end(2), size(model.H, 1));
    goalCol  = saturateIndex(model.end(1), size(model.H, 2));

    startZ = model.start(3) + model.H(startRow, startCol);
    goalZ  = model.end(3) + model.H(goalRow, goalCol);

    plot3(model.start(1), model.start(2), startZ, 'ks', 'MarkerFaceColor', 'k', 'DisplayName', 'Start');
    plot3(model.end(1), model.end(2), goalZ, 'ko', 'MarkerFaceColor', 'k', 'DisplayName', 'Goal');

end

function result = NMOPSO(config)

    if nargin < 1 || isempty(config)
        config = struct();
    end

    params = buildNMOPSOParams(config);

    if ~isempty(params.rngSeed)
        rng(params.rngSeed, 'twister');
    else
        rng('shuffle', 'twister');
    end

    tStart = tic;

    %% Problem Definition
    model = CreateModel(params.visualize); % Create search map and parameters
    
    nVar=model.n;       % Number of Decision Variables = searching dimension of PSO = number of path nodes
    
    VarSize=[1 nVar];   % Size of Decision Variables Matrix
    
    % Lower and upper Bounds of particles (Variables)
    VarMin.x=model.xmin;           
    VarMax.x=model.xmax;           
    VarMin.y=model.ymin;           
    VarMax.y=model.ymax;           
    VarMin.z=model.zmin;           
    VarMax.z=model.zmax;                 
    
    VarMax.r=3*norm(model.start-model.end)/nVar;  % r is distance
    VarMin.r=VarMax.r/9;
    
    % Inclination (elevation)
    AngleRange = params.angleRangeScale * (pi/4); % Limit the angle range for better solutions
    VarMin.psi=-AngleRange;            
    VarMax.psi=AngleRange;          
    
    % Azimuth 
    VarMin.phi=-AngleRange;            
    VarMax.phi=AngleRange;          
    
    % Lower and upper Bounds of 
    alpha=0.5;
    VelMax.r=alpha*(VarMax.r-VarMin.r);    
    VelMin.r=-VelMax.r;                    
    VelMax.psi=alpha*(VarMax.psi-VarMin.psi);    
    VelMin.psi=-VelMax.psi;                    
    VelMax.phi=alpha*(VarMax.phi-VarMin.phi);    
    VelMin.phi=-VelMax.phi;   
    
    CostFunction=@(x) MyCost(x,model,VarMin);    % Cost Function
    evaluatePosition = @(pos) CostFunction(SphericalToCart2(pos, model));
    
    %% PSO Parameters
    
    dummy_output = CostFunction(struct('x', ones(1, model.n), 'y', ones(1, model.n), 'z', ones(1, model.n)));
    nObj = numel(dummy_output);                   % Determine the number of objectives
    
    MaxIt = params.maxIterations;          % Maximum Number of Iterations
    
    nPop = params.populationSize;          % Population Size (Swarm Size)
            
    nRep = params.repositorySize;          % Repository Size
    
    w = params.inertiaWeight;              % Inertia Weight
    wdamp = params.inertiaDamp;            % Inertia Weight Damping Ratio
    c1Base = params.c1;                    % Personal Learning Coefficient
    c2Base = params.c2;                    % Global Learning Coefficient
    
    nGrid = params.nGrid;                  % Number of Grids per Dimension
    alpha = params.gridInflation;          % Inflation Rate
    
    beta = params.leaderSelectionPressure; % Leader Selection Pressure
    gamma = params.deletionSelectionPressure; % Deletion Selection Pressure
    
    mu = params.mutationRate;              % Mutation Rate
    delta = params.delta;                  % delta = num(rep)/10
    
    %% Initialization
    % Create Empty Particle Structure
    empty_particle.Position=[];
    empty_particle.Velocity=[];
    empty_particle.Cost=[];
    empty_particle.Best.Position=[];
    empty_particle.Best.Cost=[];
    empty_particle.IsDominated = [];
    empty_particle.GridIndex = [];
    empty_particle.GridSubIndex = [];
    empty_particle.WeightVector = [];
    
    % Initialize Global Best
    GlobalBest.Cost=Inf(nObj,1); % Minimization problem
    
    % Create an empty Particles Matrix, each particle is a solution (searching path)
    particle=repmat(empty_particle,nPop,1);
    
    isInit = false;
    initAttempt = 0;
    while (~isInit)
        initAttempt = initAttempt + 1;
        if params.verbose
            fprintf('Initialising population (attempt %d)...\n', initAttempt);
        end

        if params.enableSobol
            sobolPositions = GenerateSobolPositions(nPop, VarSize, VarMin, VarMax, initAttempt - 1);
        else
            sobolPositions = [];
        end
    
        for i=1:nPop
    
            % Initialize Position
            if params.enableSobol
                particle(i).Position = sobolPositions(i);
            else
                particle(i).Position=CreateRandomSolution(VarSize,VarMin,VarMax);
            end
    
            % Initialize Velocity
            particle(i).Velocity.r=zeros(VarSize);
            particle(i).Velocity.psi=zeros(VarSize);
            particle(i).Velocity.phi=zeros(VarSize);
    
            % Evaluation with optional opposition
            particle(i).Position = ClampPosition(particle(i).Position, VarMin, VarMax);
            particleCost = evaluatePosition(particle(i).Position);
    
            if params.enableOppositionInit
                oppPosition = CreateOppositeSolution(particle(i).Position, VarMin, VarMax);
                oppCost = evaluatePosition(oppPosition);
                if Dominates(oppCost, particleCost)
                    particle(i).Position = oppPosition;
                    particleCost = oppCost;
                end
            end
    
            particle(i).Cost = particleCost;
    
            % Update Personal Best
            particle(i).Best.Position=particle(i).Position;
            particle(i).Best.Cost=particle(i).Cost;

            if params.enableWeightedLeaders
                particle(i).WeightVector = SampleWeightVector(nObj);
            else
                particle(i).WeightVector = ones(1, nObj) / nObj;
            end
    
            % Update Global Best
            if Dominates(particle(i).Best.Cost,GlobalBest.Cost)
                GlobalBest=particle(i).Best;
                isInit = true;
            end
        end
    end
    
    % Array to Hold Best Cost Values at Each Iteration
    BestCost=zeros(MaxIt,nObj);
    
    % Determine Domination
    particle = DetermineDomination(particle);
    
    rep = particle(~[particle.IsDominated]); % the un-dominated 
    % rep.GridSubIndex = [];
    % rep.GridIndex = [];
    
    Grid = CreateGrid(rep, nGrid, alpha);
    
    for i = 1:numel(rep)
        rep(i) = FindGridIndex(rep(i), Grid);
    end
    
    %% PSO Main Loop
    
    for it=1:(MaxIt)
    
        progress = (it-1)/max(MaxIt-1,1);
        if params.timeVaryingInertia
            wCurrent = params.wMax - (params.wMax - params.wMin) * progress;
        else
            wCurrent = w;
        end

        if params.adaptiveAcceleration
            c1Current = params.c1Range(1) - (params.c1Range(1) - params.c1Range(2)) * progress;
            c2Current = params.c2Range(1) + (params.c2Range(2) - params.c2Range(1)) * progress;
        else
            c1Current = c1Base;
            c2Current = c2Base;
        end
    
        % Select Global Leader for reporting
        GlobalLeader = SelectLeader(rep, beta);
        if params.enableObjectiveFocus && ~isempty(rep)
            GlobalLeader = ApplyObjectiveFocus(GlobalLeader, rep, params);
        end
        BestCost(it,:) = GlobalLeader.Cost(:)';
        
        for i=1:nPop   
            
            % select leader = update global best
            leader = GlobalLeader;
            if params.enableWeightedLeaders && ~isempty(rep)
                leaderCandidate = WeightedLeaderSelection(rep, particle(i).WeightVector);
                if ~isempty(leaderCandidate)
                    leader = leaderCandidate;
                end
            end
            if params.enableF1Focus && rand < params.f1FocusProbability
                f1Leader = GetObjectiveBest(rep, 1);
                if ~isempty(f1Leader)
                    leader = f1Leader;
                end
            end
            
            
            % ----------------------r Part--------------------------        
            % Update Velocity
            particle(i).Velocity.r = wCurrent*particle(i).Velocity.r ...
                + c1Current*rand(VarSize).*(particle(i).Best.Position.r-particle(i).Position.r) ...
                + c2Current*rand(VarSize).*(leader.Position.r-particle(i).Position.r);
    
            % Update Velocity Bounds
            particle(i).Velocity.r = max(particle(i).Velocity.r,VelMin.r);
            particle(i).Velocity.r = min(particle(i).Velocity.r,VelMax.r);
    
            % Update Position
            particle(i).Position.r = particle(i).Position.r + particle(i).Velocity.r;
    
            % Velocity Mirroring
            % If a particle moves out of the range, it will moves backward next
            % time
            OutOfTheRange=(particle(i).Position.r<VarMin.r | particle(i).Position.r>VarMax.r);
            particle(i).Velocity.r(OutOfTheRange)=-particle(i).Velocity.r(OutOfTheRange);
    
            % Update Position Bounds
            particle(i).Position.r = max(particle(i).Position.r,VarMin.r);
            particle(i).Position.r = min(particle(i).Position.r,VarMax.r);
    
            
            % -------------------psi Part----------------------
    
            % Update Velocity
            particle(i).Velocity.psi = wCurrent*particle(i).Velocity.psi ...
                + c1Current*rand(VarSize).*(particle(i).Best.Position.psi-particle(i).Position.psi) ...
                + c2Current*rand(VarSize).*(leader.Position.psi-particle(i).Position.psi);
    
            % Update Velocity Bounds
            particle(i).Velocity.psi = max(particle(i).Velocity.psi,VelMin.psi);
            particle(i).Velocity.psi = min(particle(i).Velocity.psi,VelMax.psi);
    
            % Update Position
            particle(i).Position.psi = particle(i).Position.psi + particle(i).Velocity.psi;
    
            % Velocity Mirroring
            OutOfTheRange=(particle(i).Position.psi<VarMin.psi | particle(i).Position.psi>VarMax.psi);
            particle(i).Velocity.psi(OutOfTheRange)=-particle(i).Velocity.psi(OutOfTheRange);
    
            % Update Position Bounds
            particle(i).Position.psi = max(particle(i).Position.psi,VarMin.psi);
            particle(i).Position.psi = min(particle(i).Position.psi,VarMax.psi);

            if params.enablePsiAnneal
                annealFactor = max(params.psiAnnealFloor, 1 - params.psiAnnealRate * progress);
                particle(i).Position.psi = particle(i).Position.psi * annealFactor;
                particle(i).Position.psi = max(particle(i).Position.psi,VarMin.psi);
                particle(i).Position.psi = min(particle(i).Position.psi,VarMax.psi);
            end
    
            
            % -----------------------Phi part----------------------------------
            % Update Velocity
            particle(i).Velocity.phi = wCurrent*particle(i).Velocity.phi ...
                + c1Current*rand(VarSize).*(particle(i).Best.Position.phi-particle(i).Position.phi) ...
                + c2Current*rand(VarSize).*(leader.Position.phi-particle(i).Position.phi);
    
            % Update Velocity Bounds
            particle(i).Velocity.phi = max(particle(i).Velocity.phi,VelMin.phi);
            particle(i).Velocity.phi = min(particle(i).Velocity.phi,VelMax.phi);
    
            % Update Position
            particle(i).Position.phi = particle(i).Position.phi + particle(i).Velocity.phi;
    
            % Velocity Mirroring
            OutOfTheRange=(particle(i).Position.phi<VarMin.phi | particle(i).Position.phi>VarMax.phi);
            particle(i).Velocity.phi(OutOfTheRange)=-particle(i).Velocity.phi(OutOfTheRange);
    
            % Update Position Bounds
            particle(i).Position.phi = max(particle(i).Position.phi,VarMin.phi);
            particle(i).Position.phi = min(particle(i).Position.phi,VarMax.phi);
    
                    
            %----------------------- Evaluation------------------------
            particle(i).Cost = evaluatePosition(particle(i).Position);
            
            %------ Apply mutation-------
            pm = (1-progress)^(1/mu);
            if rand<pm
                if params.useVariantMutation
                    NewSol.Position = AdaptiveMutate(particle(i),rep,params,VarMin,VarMax);
                else
                    NewSol.Position = Mutate(particle(i),rep,delta,VarMax,VarMin);
                end
                NewSol.Position = ClampPosition(NewSol.Position, VarMin, VarMax);
                NewSol.Cost = evaluatePosition(NewSol.Position);
                if Dominates(NewSol, particle(i))
                    particle(i).Position = NewSol.Position;
                    particle(i).Cost = NewSol.Cost;
    
                elseif Dominates(particle(i),NewSol)
                    %do nothing
    
                else
                    if rand < 0.5
                        particle(i).Position = NewSol.Position;
                        particle(i).Cost = NewSol.Cost;
                    end
                end
            end

            if params.enableDifferential && numel(rep) >= 3 && rand < params.deProbability
                DiffSol.Position = DifferentialLearning(particle(i), rep, params, VarMin, VarMax);
                DiffSol.Cost = evaluatePosition(DiffSol.Position);
                if Dominates(DiffSol, particle(i))
                    particle(i).Position = DiffSol.Position;
                    particle(i).Cost = DiffSol.Cost;
                elseif ~Dominates(particle(i), DiffSol) && rand < 0.5
                    particle(i).Position = DiffSol.Position;
                    particle(i).Cost = DiffSol.Cost;
                end
            end

            if params.enablePathCompression && rand < params.pathCompressionProbability
                meanR = mean(particle(i).Position.r);
                particle(i).Position.r = (1 - params.pathCompressionFactor) * particle(i).Position.r ...
                    + params.pathCompressionFactor * meanR;
                particle(i).Position = ClampPosition(particle(i).Position, VarMin, VarMax);
                particle(i).Cost = evaluatePosition(particle(i).Position);
            end
            % Update Personal Best
                
            if Dominates(particle(i), particle(i).Best)
    
                particle(i).Best.Position=particle(i).Position;
                particle(i).Best.Cost=particle(i).Cost;
                
            elseif Dominates(particle(i).Best, particle(i))
                % Do Nothing
                
            else
                if rand<0.5
                    particle(i).Best.Position = particle(i).Position;
                    particle(i).Best.Cost = particle(i).Cost;
                end
            end
    
        end
        
        if params.enablePeriodicOpposition && params.periodicOppositionInterval > 0 ...
                && mod(it, params.periodicOppositionInterval) == 0
            particle = ApplyOppositionRefresh(particle, params, VarMin, VarMax, evaluatePosition);
        end
        
        % Determine Domination
        particle = DetermineDomination(particle);
    
        % Add Non-Dominated Particles to REPOSITORY
        rep = [rep
             particle(~[particle.IsDominated])]; %#ok
        
        % Determine Domination of New Resository Members
        rep = DetermineDomination(rep);
        
        % Keep only Non-Dminated Members in the Repository
        rep = rep(~[rep.IsDominated]);
        
        % Update Grid
        Grid = CreateGrid(rep, nGrid, alpha);
        
        % Update Grid Indices
        for i = 1:numel(rep)
            rep(i) = FindGridIndex(rep(i), Grid);
        end
        
        % Check if Repository is Full
        if numel(rep)>nRep
            Extra = numel(rep)-nRep;
            for e = 1:Extra
                rep = DeleteOneRepMember(rep, gamma);
            end   
        end
        
        % Inertia Weight Damping
        if ~params.timeVaryingInertia
            w=w*wdamp;
        end
    
    %     Show Iteration Information 
        if params.verbose && (mod(it, 20) == 0 || it == 1)
            fprintf('Iteration %d: Path=%.5f, Threat=%.5f, Altitude=%.5f, Smoothness=%.5f\n', ...
                    it, BestCost(it,1), BestCost(it,2), BestCost(it,3), BestCost(it,4));
        end
    end
    
    GlobalBest = SelectLeader(rep, beta);
    if params.enableObjectiveFocus && ~isempty(rep)
        GlobalBest = ApplyObjectiveFocus(GlobalBest, rep, params);
    end
    
    %% Plot results
    % Calculate F1-F4 performance metrics
    final_metrics = calculatePerformanceMetrics(rep, nObj);
    
    % Display F1-F4 metrics
    if params.verbose
        fprintf('\n=== NMOPSO Performance Metrics (F1-F4 Objectives) ===\n');
        fprintf('F1=Path Length, F2=Threat Avoidance, F3=Altitude, F4=Smoothness\n\n');
        fprintf('F1 (Path): Max=%.4f, Min=%.4f, Mean=%.4f, Std=%.4f\n', ...
                final_metrics.F1_max, final_metrics.F1_min, final_metrics.F1_mean, final_metrics.F1_std);
        fprintf('F2 (Threat): Max=%.4f, Min=%.4f, Mean=%.4f, Std=%.4f\n', ...
                final_metrics.F2_max, final_metrics.F2_min, final_metrics.F2_mean, final_metrics.F2_std);
        fprintf('F3 (Altitude): Max=%.4f, Min=%.4f, Mean=%.4f, Std=%.4f\n', ...
                final_metrics.F3_max, final_metrics.F3_min, final_metrics.F3_mean, final_metrics.F3_std);
        fprintf('F4 (Smooth): Max=%.4f, Min=%.4f, Mean=%.4f, Std=%.4f\n\n', ...
                final_metrics.F4_max, final_metrics.F4_min, final_metrics.F4_mean, final_metrics.F4_std);
    end
    
    % Best solution
    BestPosition = SphericalToCart2(GlobalBest.Position,model);
    smooth = 1;
    if params.visualize
        PlotSolution(BestPosition,model,smooth);
    end

    result.variantKey = params.variantKey;
    result.bestCost = GlobalBest.Cost(:)';
    result.finalMetrics = final_metrics;
    result.bestPosition = BestPosition;
    result.history = BestCost;
    result.repository = rep;
    result.runtime = toc(tStart);
    result.params = params;
    result.success = true;
end

function params = buildNMOPSOParams(config)

    params.variantKey = 'baseline';
    params.populationSize = 100;
    params.repositorySize = 50;
    params.maxIterations = 500;
    params.inertiaWeight = 1.0;
    params.inertiaDamp = 0.98;
    params.c1 = 1.5;
    params.c2 = 1.5;
    params.nGrid = 5;
    params.gridInflation = 0.1;
    params.leaderSelectionPressure = 2;
    params.deletionSelectionPressure = 2;
    params.mutationRate = 0.5;
    params.delta = 20;
    params.visualize = true;
    params.verbose = true;
    params.enableSobol = false;
    params.enableOppositionInit = false;
    params.enablePeriodicOpposition = false;
    params.periodicOppositionInterval = 0;
    params.periodicOppositionFraction = 0.2;
    params.timeVaryingInertia = false;
    params.wMax = params.inertiaWeight;
    params.wMin = params.inertiaWeight;
    params.adaptiveAcceleration = false;
    params.c1Range = [params.c1 params.c1];
    params.c2Range = [params.c2 params.c2];
    params.enableDifferential = false;
    params.deProbability = 0;
    params.deScalingFactor = 0.5;
    params.useVariantMutation = false;
    params.mutationScale = 0.25;
    params.rngSeed = [];
    params.storeHistory = true;
    params.angleRangeScale = 1.0;
    params.enableObjectiveFocus = false;
    params.focusAdoptionProbability = 0.5;
    params.enablePathCompression = false;
    params.pathCompressionFactor = 0.3;
    params.pathCompressionProbability = 0.3;
    params.enableWeightedLeaders = false;
    params.enablePsiAnneal = false;
    params.psiAnnealRate = 0.0;
    params.psiAnnealFloor = 0.2;
    params.enableF1Focus = false;
    params.f1FocusProbability = 0.2;

    userFields = fieldnames(config);
    for i = 1:numel(userFields)
        field = userFields{i};
        if isfield(params, field)
            params.(field) = config.(field);
        end
    end

    switch lower(string(params.variantKey))
        case {"baseline","nmopso"}
            % keep defaults
        case {"asonmopso","sobol-opposition","adaptive"}
            params.enableSobol = true;
            params.enableOppositionInit = true;
            params.enablePeriodicOpposition = true;
            params.periodicOppositionInterval = 90;
            params.periodicOppositionFraction = 0.2;
            params.timeVaryingInertia = true;
            params.wMax = 0.95;
            params.wMin = 0.35;
            params.adaptiveAcceleration = true;
            params.c1Range = [2.2 1.2];
            params.c2Range = [0.7 2.6];
            params.enableDifferential = true;
            params.deProbability = 0.30;
            params.deScalingFactor = 0.55;
            params.useVariantMutation = true;
            params.mutationScale = 0.28;
            params.angleRangeScale = 0.8;
            params.enableObjectiveFocus = true;
            params.focusAdoptionProbability = 0.65;
            params.enablePathCompression = true;
            params.pathCompressionFactor = 0.35;
            params.pathCompressionProbability = 0.4;
            params.enableWeightedLeaders = true;
            params.enableF1Focus = true;
            params.f1FocusProbability = 0.4;
            params.enablePsiAnneal = true;
            params.psiAnnealRate = 0.5;
            params.psiAnnealFloor = 0.2;
        otherwise
            error('Unsupported NMOPSO variant: %s', params.variantKey);
    end

end

function positions = GenerateSobolPositions(nPop, VarSize, VarMin, VarMax, blockOffset)

    nVar = VarSize(2);
    dim = 3 * nVar;
    skip = blockOffset * nPop;
    try
        sob = sobolset(dim, 'Skip', max(1, skip + 1), 'Leap', 1);
        sob = scramble(sob, 'MatousekAffineOwen');
        samples = net(sob, nPop);
    catch
        samples = rand(nPop, dim);
    end

    positions = repmat(struct('r', zeros(VarSize), 'psi', zeros(VarSize), 'phi', zeros(VarSize)), nPop, 1);
    rangeR = VarMax.r - VarMin.r;
    rangePsi = VarMax.psi - VarMin.psi;
    rangePhi = VarMax.phi - VarMin.phi;

    for idx = 1:nPop
        sample = samples(idx, :);
        positions(idx).r = VarMin.r + sample(1:nVar) * rangeR;
        positions(idx).psi = VarMin.psi + sample(nVar+1:2*nVar) * rangePsi;
        positions(idx).phi = VarMin.phi + sample(2*nVar+1:end) * rangePhi;
    end

end

function pos = ClampPosition(pos, VarMin, VarMax)

    pos.r = min(max(pos.r, VarMin.r), VarMax.r);
    pos.psi = min(max(pos.psi, VarMin.psi), VarMax.psi);
    pos.phi = min(max(pos.phi, VarMin.phi), VarMax.phi);

end

function opp = CreateOppositeSolution(sol, VarMin, VarMax)

    opp = sol;
    opp.r = VarMin.r + VarMax.r - sol.r;
    opp.psi = VarMin.psi + VarMax.psi - sol.psi;
    opp.phi = VarMin.phi + VarMax.phi - sol.phi;
    opp = ClampPosition(opp, VarMin, VarMax);

end

function newPos = AdaptiveMutate(particle, rep, params, VarMin, VarMax)

    nVar = numel(particle.Position.r);
    if isempty(rep)
        guidePos = particle.Best.Position;
    else
        guidePos = rep(randi(numel(rep))).Position;
    end

    scale = params.mutationScale;
    newPos = particle.Position;
    newPos.r = particle.Position.r + scale * randn(1, nVar) .* (particle.Best.Position.r - guidePos.r);
    newPos.psi = particle.Position.psi + scale * randn(1, nVar) .* (particle.Best.Position.psi - guidePos.psi);
    newPos.phi = particle.Position.phi + scale * randn(1, nVar) .* (particle.Best.Position.phi - guidePos.phi);
    newPos = ClampPosition(newPos, VarMin, VarMax);

end

function diffPos = DifferentialLearning(particle, rep, params, VarMin, VarMax)

    if numel(rep) < 3
        diffPos = particle.Position;
        return;
    end

    idx = randperm(numel(rep), 3);
    a = rep(idx(1)).Position;
    b = rep(idx(2)).Position;
    c = rep(idx(3)).Position;

    diffPos = particle.Position;
    F = params.deScalingFactor;
    diffPos.r = a.r + F * (b.r - c.r);
    diffPos.psi = a.psi + F * (b.psi - c.psi);
    diffPos.phi = a.phi + F * (b.phi - c.phi);
    diffPos = ClampPosition(diffPos, VarMin, VarMax);

end

function particle = ApplyOppositionRefresh(particle, params, VarMin, VarMax, evaluatePosition)

    numParticles = numel(particle);
    numToRefresh = max(1, round(params.periodicOppositionFraction * numParticles));
    composite = zeros(numParticles, 1);
    for i = 1:numParticles
        composite(i) = sum(particle(i).Cost(:));
        if isnan(composite(i))
            composite(i) = inf;
        end
    end
    [~, order] = sort(composite, 'descend');
    idxList = order(1:min(numToRefresh, numParticles));

    for k = 1:numel(idxList)
        idx = idxList(k);
        oppPos = CreateOppositeSolution(particle(idx).Position, VarMin, VarMax);
        oppCost = evaluatePosition(oppPos);
        if Dominates(oppCost, particle(idx).Cost)
            particle(idx).Position = oppPos;
            particle(idx).Cost = oppCost;
            particle(idx).Best.Position = oppPos;
            particle(idx).Best.Cost = oppCost;
        end
    end

end

function leader = ApplyObjectiveFocus(currentLeader, rep, params)

    leader = currentLeader;
    if isempty(rep)
        return;
    end

    costsMatrix = horzcat(rep.Cost);
    if isempty(costsMatrix)
        return;
    end

    objStd = std(costsMatrix, 0, 2, 'omitnan');
    if all(~isfinite(objStd))
        return;
    end

    [~, focusIdx] = max(objStd);
    [~, bestIdx] = min(costsMatrix(focusIdx, :));
    focusCandidate = rep(bestIdx);

    if Dominates(focusCandidate, currentLeader) || rand < params.focusAdoptionProbability
        leader = focusCandidate;
    end

end

function weight = SampleWeightVector(nObj)

    vals = rand(1, nObj);
    vals(vals == 0) = eps;
    weight = vals / sum(vals);

end

function leader = WeightedLeaderSelection(rep, weightVec)

    leader = [];
    if isempty(rep) || isempty(weightVec)
        return;
    end
    costs = horzcat(rep.Cost);
    if isempty(costs)
        return;
    end
    utopian = min(costs, [], 2);
    weightVec = weightVec(:)';
    bestScore = inf;
    for i = 1:numel(rep)
        c = rep(i).Cost(:)';
        scalar = max(weightVec .* abs(c - utopian')) + 1e-3 * sum(weightVec .* c);
        if scalar < bestScore
            bestScore = scalar;
            leader = rep(i);
        end
    end

end

function bestSol = GetObjectiveBest(rep, objIdx)

    bestSol = [];
    if isempty(rep) || objIdx < 1
        return;
    end
    costs = horzcat(rep.Cost);
    if isempty(costs)
        return;
    end
    [~, idx] = min(costs(objIdx, :));
    if idx > 0 && idx <= numel(rep)
        bestSol = rep(idx);
    end

end

function metrics = calculatePerformanceMetrics(archive, nObj)
    if isempty(archive)
        % Initialize all F1-F4 statistics to default values
        metrics.F1_max = 0; metrics.F1_min = 0; metrics.F1_mean = 0; metrics.F1_std = 0;
        metrics.F2_max = 0; metrics.F2_min = 0; metrics.F2_mean = 0; metrics.F2_std = 0;
        metrics.F3_max = 0; metrics.F3_min = 0; metrics.F3_mean = 0; metrics.F3_std = 0;
        metrics.F4_max = 0; metrics.F4_min = 0; metrics.F4_mean = 0; metrics.F4_std = 0;
        return;
    end
    
    % Extract cost values for all solutions in archive
    % Each archive(i).Cost is a column vector [J1; J2; J3; J4], so transpose and concatenate
    costs = horzcat(archive.Cost)'; % Each row is a solution, each column is an objective
    
    % Calculate statistics for F1 (Path Length)
    F1_values = costs(:, 1);
    metrics.F1_max = max(F1_values);
    metrics.F1_min = min(F1_values);
    metrics.F1_mean = mean(F1_values);
    metrics.F1_std = std(F1_values);
    
    % Calculate statistics for F2 (Threat Avoidance)
    F2_values = costs(:, 2);
    metrics.F2_max = max(F2_values);
    metrics.F2_min = min(F2_values);
    metrics.F2_mean = mean(F2_values);
    metrics.F2_std = std(F2_values);
    
    % Calculate statistics for F3 (Altitude)
    F3_values = costs(:, 3);
    metrics.F3_max = max(F3_values);
    metrics.F3_min = min(F3_values);
    metrics.F3_mean = mean(F3_values);
    metrics.F3_std = std(F3_values);
    
    % Calculate statistics for F4 (Smoothness)
    F4_values = costs(:, 4);
    metrics.F4_max = max(F4_values);
    metrics.F4_min = min(F4_values);
    metrics.F4_mean = mean(F4_values);
    metrics.F4_std = std(F4_values);

    % Hypervolume Calculation
    % Reference point: Slightly worse than max normalized cost (usually 1.0)
    refPoint = [1.2; 1.2; 1.2; 1.2];
    metrics.Hypervolume = CalculateHypervolume(archive, refPoint, 10000);
end   
    
function hv = CalculateHypervolume(archive, refPoint, numSamples)
    if isempty(archive)
        hv = 0;
        return;
    end
    costs = horzcat(archive.Cost); % nObj x nSol
    [nObj, ~] = size(costs);
    
    % Bounds for MC
    minVals = zeros(nObj, 1); 
    maxVals = refPoint(:);
    
    % Monte Carlo
    samples = rand(nObj, numSamples) .* (maxVals - minVals) + minVals;
    
    dominatedCount = 0;
    
    % Check domination
    % A sample is dominated if there exists AT LEAST ONE solution S in archive such that S dominates Sample.
    % For minimization: S <= Sample (all dim).
    
    for i = 1:numSamples
        s = samples(:, i);
        % Check if 's' is dominated by any column in 'costs'
        % domination: all(costs <= s)
        isDominated = any(all(costs <= s, 1));
        if isDominated
            dominatedCount = dominatedCount + 1;
        end
    end
    
    totalVolume = prod(maxVals - minVals);
    hv = (dominatedCount / numSamples) * totalVolume;
end

function A = TransfomationMatrix(r,phi,psi)

Rot_z = [ cos(phi), -sin(phi), 0, 0;...
          sin(phi),  cos(phi), 0, 0;...
                 0,         0, 1, 0;...
                 0,         0, 0, 1];
             
Rot_y = [ cos(-psi), 0, sin(-psi), 0;...
                  0, 1,         0, 0;...
         -sin(-psi), 0, cos(-psi), 0;...
                  0, 0,         0, 1];
 
Trans_x = [1 0 0 r;...
           0 1 0 0;...
           0 0 1 0;...
           0 0 0 1];

A = Rot_z*Rot_y*Trans_x;

end
    
    % the positive direction is counterclockwise


function position = SphericalToCart2(solution,model)
    %% solution of sphere space
    r = solution.r;
    phi = solution.phi;
    psi = solution.psi;
    
    %% find the start matrix
    %start position is 4*4 matrix that including postion and orientation
    xs = model.start(1);
    ys = model.start(2);
    zs = model.start(3);
    %supplement the start orientation
    start = [1, 0, 0, xs;...
             0, 1, 0, ys;...
             0, 0, 1, zs;...
             0, 0, 0,  1];
    dirVector = model.end - model.start;
    
    phistart = atan2(dirVector(2),dirVector(1));
    psistart = atan2(dirVector(3),norm([dirVector(1),dirVector(2)]));
    
    dir = TransfomationMatrix(0,phistart,psistart);
    startPosition = start*dir;
    
    %% find the position of each particle
    % T is the transformation matrix from start position to i position
    T(1).value = TransfomationMatrix(r(1),phi(1),psi(1));
    pos(1).value = startPosition*T(1).value;
    
    x(1) = pos(1).value(1,4);
    x(1) = max(model.xmin,x(1));
    x(1) = min(model.xmax,x(1));
    
    y(1) = pos(1).value(2,4);
    y(1) = max(model.ymin,y(1));
    y(1) = min(model.ymax,y(1));
    
    z(1) = pos(1).value(3,4);
    z(1) = max(model.zmin,z(1));
    z(1) = min(model.zmax,z(1));
    
    for i=2:model.n
       
       T(i).value = T(i-1).value*TransfomationMatrix(r(i),phi(i),psi(i));
       pos(i).value = startPosition*T(i).value;
      
       x(i) = pos(i).value(1,4);
       x(i) = max(model.xmin,x(i));
       x(i) = min(model.xmax,x(i));
       
       y(i) = pos(i).value(2,4);
       y(i) = max(model.ymin,y(i));
       y(i) = min(model.ymax,y(i));
       
       z(i) = pos(i).value(3,4);
       z(i) = max(model.zmin,z(i));
       z(i) = min(model.zmax,z(i));
    
    end
    
    position.x = x;
    position.y = y;
    position.z = z;
end

function leader = SelectLeader(rep, beta)

    % Grid Index of All Repository Members
    GI = [rep.GridIndex];
    
    % Occupied Cells
    OC = unique(GI); % unique() find and sort unique values in an array
    
    % Number of Particles in Occupied Cells
    N = zeros(size(OC));
    for k = 1:numel(OC)
        N(k) = numel(find(GI == OC(k)));
    end
    
    % Selection Probabilities
    P = exp(-beta*N);
    P = P/sum(P);
    
    % Selected Cell Index
    sci = RouletteWheelSelection(P);
    
    % Selected Cell
    sc = OC(sci);
    
    % Selected Cell Members
    SCM = find(GI == sc);
    
    % Selected Member Index
    smi = randi([1 numel(SCM)]);
    
    % Selected Member
    sm = SCM(smi);
    
    % Leader
    leader = rep(sm);

end

function i = RouletteWheelSelection(P)

    r = rand;
    
    C = cumsum(P); % cumulative sum
    
    i = find(r <= C, 1, 'first');

end

%{
 This function will plot:
- model with a terrain map and obstacles
- solutions with different views
%}

function PlotSolution(sol,model,smooth)

    if ~isfield(model, 'plotEnabled') || ~model.plotEnabled
        return;
    end

    %% Plot 3D view
    figure(1)
    PlotModel(model)
    
    x=sol.x;
    y=sol.y;
    z=sol.z;
    
    % Start location
    xs=model.start(1);
    ys=model.start(2);
    zs=model.start(3);
    
    % Final location
    xf=model.end(1);
    yf=model.end(2);
    zf=model.end(3);
    
    x_all = [xs x xf];
    y_all = [ys y yf];
    z_all = [zs z zf];

    N = size(x_all,2); % real path length
    
   % Path height is relative to the ground height
    for i = 1:N
        z_map = model.H(round(y_all(i)),round(x_all(i)));
        z_all(i) = z_all(i) + z_map;
    end
    
    % given data in a point matrix, xyz, which is 3 x number of points
    xyz = [x_all;y_all;z_all];
    [ndim,npts]=size(xyz);
    xyzp=zeros(size(xyz));
    for k=1:ndim
       xyzp(k,:)=ppval(csaps(1:npts,xyz(k,:),smooth),1:npts);
    end
    plot3(xyzp(1,:),xyzp(2,:),xyzp(3,:),'k','LineWidth',2);

    for i=2:(N-1)
       plot3(x_all(i),y_all(i),z_all(i),'ko','MarkerSize',5,'MarkerFaceColor','y');
    end
    % plot start point
    plot3(x_all(1),y_all(1),z_all(1),'ks','MarkerSize',7,'MarkerFaceColor','k');
    % plot target point
    plot3(x_all(N),y_all(N),z_all(N),'ko','MarkerSize',7,'MarkerFaceColor','k');
    hold off;
    
    %% Plot top view
    figure(3)
    mesh(model.X,model.Y,model.H); % Plot the data
    colormap summer;                    % Default color map.
    set(gca, 'Position', [0 0 1 1]); % Fill the figure window.
    axis equal vis3d on;            % Set aspect ratio and turn off axis.
    shading interp;                  % Interpolate color across faces.
    material dull;                   % Mountains aren't shiny.
    camlight left;                   % Add a light over to the left somewhere.
    lighting gouraud;                % Use decent lighting.
    xlabel('x [m]');
    ylabel('y [m]');
    zlabel('z [m]');
    hold on
    
    % Threats as cylinders
    threats = model.threats;
    threat_num = size(threats,1);
    
    for i = 1:threat_num
        threat = threats(i,:);
        threat_x = threat(1);
        threat_y = threat(2);
        threat_z = max(max(model.H))+1;  % choose z to be the highest peak
        threat_radius = threat(4);

        for j=1:3 
        % Define circle parameters:
        % Make an array for all the angles:
        theta = linspace(0, 2 * pi, 2000);
        % Create the x and y locations at each angle:
        x = threat_radius * cos(theta) + threat_x;
        y = threat_radius * sin(theta) + threat_y;
        % Need to make a z value for every (x,y) pair:
        z = zeros(1, numel(x)) + threat_z;
        % Do the plot:
        % First plot the center:
        plot3(threat_x, threat_y, threat_z, 'o', 'color', 'red', 'MarkerSize', 3, 'MarkerFaceColor','red');
        % Next plot the circle:
        plot3(x, y, z, '-', 'color', 'red', 'LineWidth', 1);
        
        % Repeat for a smaller radius
        threat_radius = threat_radius - 20;
        end
    end

    % plot path
    plot3(xyzp(1,:),xyzp(2,:),xyzp(3,:),'k','LineWidth',2);

    for i=2:(N-1)
       plot3(x_all(i),y_all(i),z_all(i),'ko','MarkerSize',5,'MarkerFaceColor','y');
    end

    % plot start point
    plot3(x_all(1),y_all(1),z_all(1),'ks','MarkerSize',7,'MarkerFaceColor','k');

    % plot target point
    plot3(x_all(N),y_all(N),z_all(N),'ko','MarkerSize',7,'MarkerFaceColor','k');
    
    % Set top view
    view(0,90)
    hold off;
    
    
    %% Plot side view
    figure(7)
    mesh(model.X,model.Y,model.H); % Plot the data
    colormap summer;                    % Default color map.
    set(gca, 'Position', [0 0 1 1]); % Fill the figure window.
    axis equal vis3d on;            % Set aspect ratio and turn off axis.
    shading interp;                  % Interpolate color across faces.
    material dull;                   % Mountains aren't shiny.
    camlight left;                   % Add a light over to the left somewhere.
    lighting gouraud;                % Use decent lighting.
    xlabel('x [m]');
    ylabel('y [m]');
    zlabel('z [m]');
    hold on

    % plot path
    plot3(xyzp(1,:),xyzp(2,:),xyzp(3,:),'k','LineWidth',2);

    for i=2:(N-1)
       plot3(x_all(i),y_all(i),z_all(i),'ko','MarkerSize',5,'MarkerFaceColor','y');
    end

    % plot start point
    plot3(x_all(1),y_all(1),z_all(1),'ks','MarkerSize',7,'MarkerFaceColor','k');

    % plot target point
    plot3(x_all(N),y_all(N),z_all(N),'ko','MarkerSize',7,'MarkerFaceColor','k');
    
    view(90,0);
    hold off;

end

% Plot the terrain model and threats
function PlotModel(model)

    if ~isfield(model, 'plotEnabled') || ~model.plotEnabled
        return;
    end

    mesh(model.X,model.Y,model.H);   % Plot the data
    colormap summer;                 % Default color map.
    set(gca, 'Position', [0 0 1 1]); % Fill the figure window.
    axis equal vis3d on;             % Set aspect ratio and turn off axis.
    shading interp;                  % Interpolate color across faces.
    material dull;                   % Mountains aren't shiny.
    camlight left;                   % Add a light over to the left somewhere.
    lighting gouraud;                % Use decent lighting.
    xlabel('x [m]');
    ylabel('y [m]');
    zlabel('z [m]');
    hold on

    % Threats as cylinders
    threats = model.threats;
    threat_num = size(threats,1);
    h=250; % Height
    
    for i = 1:threat_num
        threat = threats(i,:);
        threat_x = threat(1);
        threat_y = threat(2);
        threat_z = threat(3);
        threat_radius = threat(4);


        [xc,yc,zc]=cylinder(threat_radius); % create a unit cylinder
        % set the center and height 
        xc=xc+threat_x;  
        yc=yc+threat_y;
        zc=zc*h+threat_z;
        c = mesh(xc,yc,zc); % plot the cylinder 
        set(c,'Edgecolor','none','Facecolor','red','FaceAlpha',.3); % set color and transparency
    end

end

function cost=MyCost(sol,model,varmin)

    J_inf = inf;
    n = model.n; % n is the number of path node, not including start point
    H = model.H; % H is the map
    
    % Input solution
    x=sol.x;
    y=sol.y;
    z=sol.z;
    
    % Start location
    xs=model.start(1);
    ys=model.start(2);
    zs=model.start(3);
    
    % Final location
    xf=model.end(1);
    yf=model.end(2);
    zf=model.end(3);
    
    x_all = [xs x xf];
    y_all = [ys y yf];
    z_all = [zs z zf];
    
    N = size(x_all,2); % Full path length
    
    % Altitude wrt sea level = z_relative + ground_level
    z_abs = zeros(1,N);
    for i = 1:N
        z_abs(i) = z_all(i) + H(round(y_all(i)),round(x_all(i)));
    end
    
    %============================================
    % J1 - Cost for path length 
    Traj = 0;
    % rmax = varmax.r;
    for i = 1:N-1
        diff = [x_all(i+1) - x_all(i);y_all(i+1) - y_all(i);z_abs(i+1) - z_abs(i)];
        if norm(diff) <= varmin.r
            Traj = 0;
            break;
        end
        Traj = Traj + norm(diff);
    end
    PP = norm([xf yf zf]-[xs ys zs]);
    J1 = abs(1 - PP/Traj);

    %==============================================
    % J2 - threats/obstacles Cost   

    % Threats/Obstacles
    threats = model.threats;
    threat_num = size(threats,1);
    
    drone_size = 1;
    danger_dist = 10*drone_size;
    
    J2 = 0;
    n2 = 0;
    for i = 1:threat_num
        threat = threats(i,:);
        threat_x = threat(1);
        threat_y = threat(2);
        threat_radius = threat(4);
        for j = 1:N-1
            % Distance between projected line segment and threat origin
            dist = DistP2S([threat_x threat_y],[x_all(j) y_all(j)],[x_all(j+1) y_all(j+1)]);
            if dist > (threat_radius + drone_size + danger_dist) % No collision
                threat_cost = 0;
                % do nothing
            elseif dist < (threat_radius + drone_size)  % Collision
                threat_cost = J_inf;
            else  % danger
                threat_cost = 1 - (dist-drone_size-threat_radius)/danger_dist;
            end
            n2 = n2+1;
            J2 = J2 + threat_cost;
        end
    end
    J2 = J2/n2;

    %==============================================
    % J3 - Altitude cost
    % Note: In this calculation, z, zmin & zmax are heights with respect to the ground
    zmax = model.zmax;
    zmin = model.zmin;
    J3 = 0;
    n3 = 0;
    for i=1:n        
        if z(i) < 0   % crash into ground
            J3_node = J_inf;
        else
            J3_node = abs(z(i) - (zmax + zmin)/2); 
        end
        J3_node = J3_node/((zmax-zmin)/2);
        n3 = n3+1;
        J3 = J3 + J3_node;
    end
    J3 = J3/n3;

    %==============================================
    % J4 - Smooth cost
    J4 = 0;
    n4 = 0;
    %find the heading angle at i position
    for i = 1:N-2   
        % P(ij)P(i,j+1)        
        for j = i:-1:1
             segment1 = [x_all(j+1); y_all(j+1); z_abs(j+1)] - [x_all(j); y_all(j); z_abs(j)];
             if nnz(segment1) ~= 0 % returns the number of nonzero elements in matrix
                 break; % --> if point(j+1) and point(j) is not coincide  
             end
        end
        
        % P(i,j+1)P(i,j+2)
        for j = i:N-2
            segment2 = [x_all(j+2); y_all(j+2); z_abs(j+2)] - [x_all(j+1); y_all(j+1); z_abs(j+1)];
             if nnz(segment2) ~= 0 
                 break;
             end
        end

        heading_angle = atan2(norm(cross(segment1,segment2)),dot(segment1,segment2));

        heading_angle = abs(heading_angle)/pi;
        n4 = n4+1;
        J4 = J4 + abs(heading_angle);
%         J4 = J4 + abs(climb_angle);
    end
    J4 = J4/n4;

    %============================================
    % Overall cost

    cost = [J1;J2;J3;J4];
end

function xnew = Mutate(x,pm,delta,VarMax,VarMin)

    nVar = numel(x.Position.r);
    pbest = x.Best;
    
    beta = tanh(delta*length(pm)); % alpha/F in reference
        
    xnew.r = x.Position.r + randn(1,nVar).*pbest.Position.r*beta;
    xnew.phi = x.Position.phi + randn(1,nVar).*pbest.Position.phi*beta;
    xnew.psi = x.Position.psi + randn(1,nVar).*pbest.Position.psi*beta;

    xnew.r = max(VarMax.r,xnew.r);
    xnew.r = min(VarMin.r,xnew.r);

    xnew.phi = max(VarMax.phi,xnew.phi);
    xnew.phi = min(VarMin.phi,xnew.phi);

    xnew.psi = max(VarMax.psi,xnew.psi);
    xnew.psi = min(VarMin.psi,xnew.psi);
end


function particle = FindGridIndex(particle, Grid)

    nObj = numel(particle.Cost);
    
    nGrid = numel(Grid(1).LB)-2;
    
    particle.GridSubIndex = zeros(1, nObj);
    idx = zeros(1, nObj);
    
    for j = 1:nObj
        
        if isempty(find(particle.Cost(j)<Grid(j).UB, 1, 'first'))
            idx(j) = nGrid;
        else
            idx(j) = find(particle.Cost(j)<Grid(j).UB, 1, 'first'); 
        end
    end
    particle.GridSubIndex = idx;

    particle.GridIndex = particle.GridSubIndex(1);
    for j = 2:nObj
        particle.GridIndex = particle.GridIndex-1;
        particle.GridIndex = nGrid*particle.GridIndex;
        particle.GridIndex = particle.GridIndex+particle.GridSubIndex(j);
    end
    
end

% Calculate the minimum Distance between a Point to a Segment

function dist = DistP2S(x,a,b)
    d_ab = norm(a-b);
    d_ax = norm(a-x);
    d_bx = norm(b-x);
    if d_ab ~= 0 
        if dot(a-b,x-b)*dot(b-a,x-a)>=0 % x is between a and b
            A = [b-a;x-a];
            dist = abs(det(A))/d_ab; % Formula of point - line distance       
        else
            dist = min(d_ax, d_bx); 
        end
    else % if a and b are identical
        dist = d_ax;
    end
end


function b = Dominates(x,y)

    if isstruct(x)
        x = x.Cost;
    end
    
    if isstruct(y)
        y = y.Cost;
    end

    b = all(x <= y) && any(x < y) && all(x < inf);
%     b = all(x <= y) && any(x < y);

end


function pop = DetermineDomination(pop)

    nPop = numel(pop);
    
    for i = 1:nPop
        pop(i).IsDominated = false;
    end
    
    % for the pop 2:nPop-1
    for i = 1:nPop-1
        
        if any(pop(i).Cost == Inf)
            pop(i).IsDominated = true;
        end
        
        for j = i+1:nPop
            
            if Dominates(pop(i), pop(j))
               pop(j).IsDominated = true;
            end
            
            if Dominates(pop(j), pop(i))
               pop(i).IsDominated = true;
            end
            
        end
        
    end
    % for the end pop
    if any(pop(end).Cost == Inf)
            pop(end).IsDominated = true;
    end

    for j = 1:nPop-1
        
        if Dominates(pop(end), pop(j))
           pop(j).IsDominated = true;
        end
        
        if Dominates(pop(j), pop(end))
           pop(end).IsDominated = true;
           break;
        end 
    end

end
function rep = DeleteOneRepMember(rep, gamma)

    % Grid Index of All Repository Members
    GI = [rep.GridIndex];
    
    % Occupied Cells
    OC = unique(GI);
    
    % Number of Particles in Occupied Cells
    N = zeros(size(OC));
    for k = 1:numel(OC)
        N(k) = numel(find(GI == OC(k)));
    end
    
    % Selection Probabilities
    P = exp(gamma*N);
    P = P/sum(P);
    
    % Selected Cell Index
    sci = RouletteWheelSelection(P);
    
    % Selected Cell
    sc = OC(sci);
    
    % Selected Cell Members
    SCM = find(GI == sc);
    
    % Selected Member Index
    smi = randi([1 numel(SCM)]);
    
    % Selected Member
    sm = SCM(smi);
    
    % Delete Selected Member
    rep(sm) = [];

end
%
% Create random paths (solutions)
% 

function sol=CreateRandomSolution(VarSize,VarMin,VarMax) 
    % Random path nodes
    sol.r=unifrnd(VarMin.r,VarMax.r,VarSize);
    sol.psi=unifrnd(VarMin.psi,VarMax.psi,VarSize);
    sol.phi=unifrnd(VarMin.phi,VarMax.phi,VarSize);
end
%{
This model is generated by:
- Loading terrain map
- Creating threats as cylinders
- Creating start and finish points
- Setting ranges and limits
%}

function model=CreateModel(plotFlag)

    if nargin < 1
        plotFlag = true;
    end

    terrainFile = 'ChrismasTerrain2.tif';
    if exist(terrainFile, 'file')
        H = double(imread(terrainFile)); % Get elevation data
        MAPSIZE_X = size(H,2); % x index: columns of H
        MAPSIZE_Y = size(H,1); % y index: rows of H
        [X,Y] = meshgrid(1:MAPSIZE_X,1:MAPSIZE_Y); % Create all (x,y) points to plot
    else
        MAPSIZE_X = 900;
        MAPSIZE_Y = 900;
        [X,Y] = meshgrid(1:MAPSIZE_X,1:MAPSIZE_Y);
        H = generateSyntheticTerrain(X, Y);
        warning('ChrismasTerrain2.tif not found. Using procedural terrain.');
    end

    H (H < 0) = 0;

    % Threats as cylinders
    R1=70;  % Radius
    x1 = 200; y1 = 230; z1 = 250; % center

    R2=70;  % Radius
    x2 = 600; y2 = 250; z2 = 250; % center
    
    R3=70;  % Radius
    x3 = 450; y3 = 550; z3 = 250; % center
    
    R4=50;  % Radius
    x4 = 700; y4 = 600; z4 = 250; % center
    
    R5=60;  % Radius
    x5 = 200; y5 = 500; z5 = 250; % center
    
    R6=60;  % Radius
    x6 = 500; y6 = 800; z6 = 250; % center
    
%     R7=60;  % Radius
%     x7 = 200; y7 = 500; z7 = 250; % center
    
    % Map limits
    xmin= 1;
    xmax= MAPSIZE_X;
    
    ymin= 1;
    ymax= MAPSIZE_Y;
    
    zmin = 100;
    zmax = 200;  
 
    % Start and end position
    start_location = [50;50;150];
    end_location = [800;800;170];
    
    % Number of path nodes (not including the start position (start node))
    n=10;
    
    % Incorporate map and searching parameters to a model
    model.start=start_location;
    model.end=end_location;
    model.n=n;
    model.xmin=xmin;
    model.xmax=xmax;
    model.zmin=zmin;
    model.ymin=ymin;
    model.ymax=ymax;
    model.zmax=zmax;
    model.MAPSIZE_X = MAPSIZE_X;
    model.MAPSIZE_Y = MAPSIZE_Y;
    model.X = X;
    model.Y = Y;
    model.H = H;
    model.threats = [x1 y1 z1 R1;x2 y2 z2 R2; x3 y3 z3 R3; x4 y4 z4 R4; x5 y5 z5 R5; ...
                    x6 y6 z6 R6];
    model.plotEnabled = plotFlag;
    if model.plotEnabled
        PlotModel(model);
    end
end

function H = generateSyntheticTerrain(X, Y)

    base = 60 * sin(0.01 * X) .* cos(0.008 * Y) + 40 * sin(0.015 * (X + Y));
    ridges = 25 * sin(0.05 * X);
    gaussian = 80 * exp(-((X - 450).^2 + (Y - 450).^2) / (2 * 200^2));
    ripples = 10 * sin(0.12 * (X + Y));
    H = base + ridges + gaussian + ripples;
    H = H - min(H(:));

end


function Grid = CreateGrid(pop, nGrid, alpha)

    c = [pop.Cost]; 
    
    cmin = min(c, [], 2); 
    cmax = max(c, [], 2);
    
    dc = cmax-cmin;
    cmin = cmin-alpha*dc;
    cmax = cmax+alpha*dc;
    
    nObj = size(c, 1); 
    
    empty_grid.LB = [];
    empty_grid.UB = [];
    Grid = repmat(empty_grid, nObj, 1);
    
    for j = 1:nObj
        
        cj = linspace(cmin(j), cmax(j), nGrid+1); 
        
        Grid(j).LB = [-inf cj];
        Grid(j).UB = [cj +inf];
        
    end

end
