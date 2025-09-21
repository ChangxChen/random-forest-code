%%  清空环境变量
warning off             % 关闭报警信息
close all               % 关闭开启的图窗
clear                   % 清空变量
clc                     % 清空命令行

%%  导入数据
res = xlsread('data4new.xlsx');

%%  划分训练集和测试集找到适合训练的最优解
s = 1;
A0 = 0;
AUC0 = 0;
acc0= 0;
testnum = size(res,1);
tic
% temp = randperm(testnum);
P_train = res(1: testnum, 1: 3);
T_train = res(1: testnum, 4);

% 转换为分类标签（TreeBagger要求）
Y_categorical = cellstr(num2str(T_train));

% 2. 留一法交叉验证初始化
n_samples = size(P_train, 1);
predicted_prob = zeros(n_samples, 1);
true_labels = T_train;

% 3. 随机森林参数设置
numTrees = 150;  % 树的数量
minLeafSize = 5; % 最小叶子节点样本数
indices = crossvalind('Kfold',testnum,testnum);
% 4. 留一法循环
%rng(42); % 固定随机种子保证可重复性
for i = 1:n_samples
    % 划分训练集和测试集
    vali = (indices == i);
    trai = ~vali;
    test_idx = find(vali==1);
    % train_idx = setdiff(1:n_samples, test_idx);
    
    X_train = P_train(trai, :);
    Y_train = Y_categorical(trai);
    X_test = P_train(vali, :);
    
    % 训练随机森林模型
    model = TreeBagger(numTrees, X_train, Y_train, ...
                      'Method', 'classification', ...
                      'MinLeafSize', minLeafSize, ...
                      'OOBPredictorImportance', 'off', ... % 关闭不必要计算
                      'NumPredictorsToSample', 'all'); % 使用所有特征分裂
    
    % 预测测试样本概率
    [~, scores] = predict(model, X_test);
    
    % 提取类别1的概率（假设类别顺序为{'0','1'}）
    class_labels = model.ClassNames;
    [~, class1_idx] = ismember('1', class_labels);
    predicted_prob(test_idx) = scores(:, class1_idx);
end

% 5. 计算性能指标
% 分类阈值设为0.5
predicted_labels = double(predicted_prob >= 0.5);
accuracy = sum(predicted_labels == true_labels) / n_samples;
fprintf('准确率: %.2f%%\n', accuracy * 100);

% 绘制ROC曲线
[~, ~, ~, AUC] = perfcurve(true_labels, predicted_prob, 1);  % 假设1是正类
% A = accuracy + AUC;
% if (accuracy>acc0 && AUC>AUC0)||(A-A0>0.08)||(AUC>0.86)
%     A0 = A;
%     acc0 = accuracy;
%     AUC0 = AUC;
%     temp_good = temp;
%     indices_good = indices;
% end
% 
% time = toc;

%% 利用最优解画ROC曲线论证模型分类精度
% temp = temp_good;
P_train = res(1: testnum, 1: 3);
T_train = res(1: testnum, 4);

Y_categorical = cellstr(num2str(T_train));

n_samples = size(P_train, 1);
predicted_prob = zeros(n_samples, 1);
true_labels = T_train;

% 3. 随机森林参数设置
%numTrees = 150;  % 树的数量
minLeafSize = 5; % 最小叶子节点样本数
indices = crossvalind('Kfold',testnum,testnum);
% 4. 留一法循环
for i = 1:n_samples
    % 划分训练集和测试集
    vali = (indices == i);
    trai = ~vali;
    test_idx = find(vali==1);
    % train_idx = setdiff(1:n_samples, test_idx);
    
    X_train = P_train(trai, :);
    Y_train = Y_categorical(trai);
    X_test = P_train(vali, :);
    
    % 训练随机森林模型
    model = TreeBagger(numTrees, X_train, Y_train, ...
                      'Method', 'classification', ...
                      'MinLeafSize', minLeafSize, ...
                      'OOBPredictorImportance', 'off', ... % 关闭不必要计算
                      'OOBPrediction', 'on', ... % 关闭不必要计算
                      'NumPredictorsToSample', 'all'); % 使用所有特征分裂
    
    % 预测测试样本概率
    [~, scores] = predict(model, X_test);
    
    % 提取类别1的概率（假设类别顺序为{'0','1'}）
    class_labels = model.ClassNames;
    [~, class1_idx] = ismember('1', class_labels);
    predicted_prob(test_idx) = scores(:, class1_idx);
end

% 绘制ROC曲线
[X_roc, Y_roc,thresholds, AUC] = perfcurve(true_labels, predicted_prob, 1);  % 假设1是正类
distances = sqrt((1 - Y_roc).^2 + X_roc.^2);
[~, idx_dist] = min(distances);
THr = thresholds(idx_dist);
% 5. 计算性能指标
predicted_labels = double(predicted_prob >= THr);
accuracy = sum(predicted_labels == true_labels) / n_samples;
numtrue = 0;
numfalse = 0;
for n = 1:n_samples
    l1 = predicted_labels(n);
    l2 = true_labels(n);
    if (l1 == l2) && (l1 == 1)
        numtrue = numtrue+1;
    end
    if (l1 == l2) && (l1 == 0)
        numfalse = numfalse+1;
    end
end
precision = numtrue/sum(predicted_labels == 1);
recall = numtrue/sum(true_labels == 1);
Sensitivity = recall;
Specificity = numfalse/sum(true_labels == 0);
fprintf('准确率: %.2f%%\n', accuracy * 100);
fprintf('精确率: %.2f%%\n', precision * 100);
fprintf('召回率: %.2f%%\n', recall * 100);
fprintf('灵敏度: %.2f%%\n', Sensitivity * 100);
fprintf('特异度: %.2f%%\n', Specificity * 100);
numtrue = 0;
% 初始化画布
figure('Units', 'centimeters', 'Position', [10 10 12 10],... % 设置出版标准尺寸
       'Color', 'white', 'Renderer', 'painters'); % 矢量渲染器
ax = gca; 
hold on;

% 核心绘图
plot(X_roc, Y_roc, 'Color', [0.2 0.4 0.8],... % 定制科技蓝
     'LineWidth', 2.5, 'LineJoin', 'round');
plot([0 1], [0 1], 'Color', [0.5 0.5 0.5],... % 灰色参考线
     'LineStyle', ':', 'LineWidth', 1.5);

% 图表美化
ax.XLim = [0 1]; 
ax.YLim = [0 1];
ax.XLabel.String = 'False Positive Rate';
ax.YLabel.String = 'True Positive Rate';
ax.Title.String = 'Receiver Operating Characteristic';
ax.FontName = 'Arial'; % 期刊标准字体
ax.FontSize = 10;
ax.LabelFontSizeMultiplier = 1.1; 
ax.TitleFontSizeMultiplier = 1.2;
ax.LineWidth = 1.2;
ax.TickDir = 'out'; % 外向刻度线
ax.TickLength = [0.015 0.015];
ax.XGrid = 'on';
ax.YGrid = 'on';
ax.GridLineStyle = '-';
ax.GridAlpha = 0.1; % 半透明网格线
ax.Box = 'on';
ax.Layer = 'top'; % 网格在数据层下方

%scatter(X_roc(idx_dist), Y_roc(idx_dist), 80, 'ro', 'filled'); %%最佳阈值

% 专业级图例（右下角定位）
legend({'Random forest', 'Random chance'},...
       'Location', 'southeast',... % 使用预定义右下角位置
       'FontSize', 9,...
       'EdgeColor', [0.4 0.4 0.4],... % 添加浅灰边框
       'Color', [1 1 1 0.9],... % 提高背景不透明度
       'Box', 'on'); 

% % 调整统计标注位置避免重叠（原0.6,0.25修改为）
% text(0.6, 0.25, sprintf('AUC = %.3f', AUC),... % X从0.6→0.45，Y从0.25→0.18
%      'FontSize', 14,...
%      'FontWeight', 'bold',...
%      'BackgroundColor', [1 1 1 0.7],...
%      'EdgeColor', 'k',...
%      'Margin', 1); % 增加文本边距


% 输出预测概率与真实标签对比
results = table(true_labels, predicted_prob, predicted_labels, ...
               'VariableNames', {'TrueLabel', 'PredictedProb', 'PredictedLabel'});
disp(results(1:10, :)); % 查看前10个样本结果


%% 计算最终模型得到重要性

finalmodel = TreeBagger(numTrees, P_train, T_train, ...
                      'Method', 'classification', ...
                      'MinLeafSize', minLeafSize, ...
                      'OOBPredictorImportance', 'on', ...
                      'OOBPrediction', 'on', ... % 关闭不必要计算
                      'NumPredictorsToSample', 'all'); % 使用所有特征分裂
importance = finalmodel.OOBPermutedPredictorDeltaError;  % 重要性

figure
plot(1: numTrees, oobError(finalmodel), 'r-', 'LineWidth', 2);
ax =gca;
ax.XLim = [0 150]; 
% ax.YLim = [0.2 0.45];
ax.XLabel.String = 'Tree numbers';
ax.YLabel.String = 'Error';
ax.Title.String = 'RF Error curve';
ax.FontName = 'Arial'; % 期刊标准字体
ax.FontSize = 10;
ax.LabelFontSizeMultiplier = 1.1; 
ax.TitleFontSizeMultiplier = 1.2;
ax.LineWidth = 1.2;
ax.TickDir = 'out'; % 外向刻度线
ax.TickLength = [0.01 0.01];
ax.XGrid = 'off';
ax.YGrid = 'on';
ax.GridLineStyle = '-';
ax.GridAlpha = 0.1; % 半透明网格线
ax.Box = 'off';
ax.Layer = 'top'; % 网格在数据层下方
hold on
line([0 150], [0.45 0.45],'linestyle','-','color','k', 'LineWidth', 1.2);
line([150 150], [0 0.45],'linestyle','-','color','k', 'LineWidth', 1.2);


figure
chara = categorical({'DV','TH','CH'});
chara = reordercats(chara,{'DV','TH','CH'});
bar(chara,importance,'FaceColor',[1 .5 0],'EdgeColor',[0 0 1])

xlabel('Characteristics')
ylabel('Importance')



