clc,clear
epsilonn = [0.8 0.82 0.84 0.86 0.88 0.9 0.92 0.94];
dt = 0.01;
warmup = 9; 
traintime = 200;
testtime = 1600; 
maxtime = warmup+traintime+testtime;  
plottime = 100;
ridge_param = 1e-1;  
warmup_pts=round(warmup/dt);
traintime_pts=round(traintime/dt);
warmtrain_pts=warmup_pts+traintime_pts;
testtime_pts=round(testtime/dt);
maxtime_pts=round(maxtime/dt);
plottime_pts=round(plottime/dt);

gamma = 0.1; 
d = 6; 
k = 4; 
skip = 4;
dlin = k*d; 
dnonlin1 = fix(dlin*(dlin+1)/2);
dnonlin2 = fix(dlin*(dlin+1)*(dlin+2)/6); 
dtot = dlin + dnonlin1 + dnonlin2; 
dtot1 = dtot+1;
t_eval = 0:dt:maxtime;

load 'data.mat'
O = [];
Y = [];
O2 = [];
for i = 1:length(epsilonn)
    xx = U(d*(i-1)+1:d*i,:);
    x = zeros(dlin,maxtime_pts);
    for delay = 1:k
        for j = delay:maxtime_pts
            if j-(delay-1)*skip<=0
                x((delay-1)*d+1:delay*d,j) = zeros(d,1);
            else
                x((delay-1)*d+1:delay*d,j) = xx(:,j-(delay-1)*skip);
            end
        end
    end


    out_train = ones(dtot,traintime_pts);
    out_train(1:dlin,:) = x(:,warmup_pts:warmtrain_pts-1);


    cnt = 0;
    for row = 1:dlin
        for column = row:dlin

            out_train(dlin+1+cnt,:) = x(row,warmup_pts:warmtrain_pts-1).*...
                x(column,warmup_pts:warmtrain_pts-1);
            cnt = cnt+1;
        end
    end

    cnt = 0;
    for row = 1:dlin
        for column = row:dlin
            for span = column:dlin

                out_train(dlin+dnonlin1+1+cnt,:) = x(row,warmup_pts:warmtrain_pts-1).*...
                    x(column,warmup_pts:warmtrain_pts-1).*x(span,warmup_pts:warmtrain_pts-1);
                cnt = cnt+1;
            end
        end
    end

    para_train = out_train + gamma*epsilonn(i);
    O1 = [ones(1,traintime_pts);para_train];
    O = [O O1];
    Y = [Y x(1:d,warmup_pts+1:warmtrain_pts)-x(1:d,warmup_pts:warmtrain_pts-1)];
end
W_out = Y*O'*pinv(O*O'+ridge_param*eye(dtot1));


% predict
ii = 5;
xx = U((ii-1)*d+1:ii*d,:);
out_test = ones(dtot,1);
x_test = zeros(dlin,testtime_pts);
x = zeros(dlin,maxtime_pts);
for delay = 1:k
    for j = delay:maxtime_pts
        if j-(delay-1)*skip<=0
            x((delay-1)*d+1:delay*d,j) = zeros(d,1);
        else
            x((delay-1)*d+1:delay*d,j) = xx(:,j-(delay-1)*skip);
        end
    end
end
x_test(:,1) = x(:,warmtrain_pts); 

for j = 1:testtime_pts
    out_test(1:dlin) = x_test(:,j);
    cnt = 0;
    for row = 1:dlin
        for column = row:dlin
            out_test(dlin+1+cnt) = x_test(row,j)*x_test(column,j);
            cnt = cnt + 1;
        end
    end
    cnt = 0;
    for row = 1:dlin
        for column = row:dlin
            for span = column:dlin
                out_test(dlin+dnonlin1+1+cnt) = x_test(row,j)*x_test(column,j)*x_test(span,j);
                cnt = cnt + 1;
            end
        end
    end
    para_test = out_test + gamma*epsilonn(ii);
    O2 = [1;para_test];
       if j<=skip-1
        for s = 0:k-1
            if s==0
                x_test(1:d,j+1) = x_test(1:d,j) + W_out*O2;
            else
                x_test(s*d+1:(s+1)*d,j+1) = x(1:d,warmtrain_pts+j-s*skip);
            end
        end
    end
    if j>=skip && j<=2*skip-1
        for s = 0:k-1
            if s==0
                x_test(1:d,j+1) = x_test(1:d,j) + W_out*O2;
            elseif s==1
                x_test(s*d+1:(s+1)*d,j+1) = x_test(1:d,j-s*skip+1);
            else
                x_test(s*d+1:(s+1)*d,j+1) = x(1:d,warmtrain_pts+j-s*skip);
            end
        end
    end
    if j>=2*skip && j<=3*skip-1
        for s = 0:k-1
            if s==0
                x_test(1:d,j+1) = x_test(1:d,j) + W_out*O2;
            elseif s==1 
                x_test(s*d+1:(s+1)*d,j+1) = x_test(1:d,j-s*skip+1);
            elseif s==2
                x_test(s*d+1:(s+1)*d,j+1) = x_test(1:d,j-s*skip+1);
            else
                x_test(s*d+1:(s+1)*d,j+1) = x(1:d,warmtrain_pts+j-s*skip);
            end
        end
    end
    if j>=3*skip
        for s=0:k-1
            if s==0
                x_test(1:d,j+1) = x_test(1:d,j) + W_out*O2;
            else
                x_test(s*d+1:(s+1)*d,j+1) = x_test(1:d,j-s*skip+1);
            end
        end
    end
end



%% plot
subplot(3,1,1)
plot(t_eval(warmtrain_pts:warmtrain_pts+plottime_pts-1)-warmup,x(1,warmtrain_pts:warmtrain_pts+plottime_pts-1),'linewidth',1.5)
hold on
plot(t_eval(warmtrain_pts:warmtrain_pts+plottime_pts-1)-warmup,x_test(1,1:plottime_pts),'linewidth',1.5)
set(gca,'linewidth',1.5)
set(gca,'fontsize',19)
set(gca,'Fontname','Times new roman')
xticklabels([]);
ylabel('$$u_1$$','Interpreter','latex','Fontname','Times new roman','FontSize',22)
xlim([200,300])


subplot(3,1,2)
plot(t_eval(warmtrain_pts:warmtrain_pts+plottime_pts-1)-warmup,x(2,warmtrain_pts:warmtrain_pts+plottime_pts-1),'linewidth',1.5)
hold on
plot(t_eval(warmtrain_pts:warmtrain_pts+plottime_pts-1)-warmup,x_test(2,1:plottime_pts),'linewidth',1.5)
set(gca,'linewidth',1.5)
set(gca,'fontsize',19)
set(gca,'Fontname','Times new roman')
xticklabels([]);
ylabel('$$v_1$$','Interpreter','latex','Fontname','Times new roman','FontSize',22)
xlim([200,300])

subplot(3,1,3)
plot(t_eval(warmtrain_pts:warmtrain_pts+plottime_pts-1)-warmup,x(3,warmtrain_pts:warmtrain_pts+plottime_pts-1),'linewidth',1.5)
hold on
plot(t_eval(warmtrain_pts:warmtrain_pts+plottime_pts-1)-warmup,x_test(3,1:plottime_pts),'linewidth',1.5)
set(gca,'linewidth',1.5)
set(gca,'fontsize',19)
set(gca,'Fontname','Times new roman')
xlabel('$$time$$','Interpreter','latex','Fontname','Times new roman','FontSize',22)
ylabel('$$s_1$$','Interpreter','latex','Fontname','Times new roman','FontSize',22)
xlim([200,300])



plot(x(1,warmtrain_pts:warmtrain_pts+plottime_pts-1),x(2,warmtrain_pts:warmtrain_pts+plottime_pts-1),'linewidth',1.5)
hold on
plot(x_test(1,1:plottime_pts),x_test(2,1:plottime_pts),'linewidth',1.5)
set(gca,'linewidth',1.5)
set(gca,'fontsize',22)
set(gca,'Fontname','Times new roman')
xlabel('$$u_1$$','Interpreter','latex','Fontname','Times new roman','FontSize',28)
ylabel('$$v_1$$','Interpreter','latex','Fontname','Times new roman','FontSize',28)


%% non-training parameter
% predict
epsilon = 0.97;
ii = 5;
xx = U((ii-1)*d+1:ii*d,:);
out_test = ones(dtot,1);
x_test = zeros(dlin,testtime_pts);
x = zeros(dlin,maxtime_pts);
for delay = 1:k
    for j = delay:maxtime_pts
        if j-(delay-1)*skip<=0
            x((delay-1)*d+1:delay*d,j) = zeros(d,1);
        else
            x((delay-1)*d+1:delay*d,j) = xx(:,j-(delay-1)*skip);
        end
    end
end
x_test(:,1) = x(:,warmtrain_pts); % 线性特征向量的初值

for j = 1:testtime_pts
    out_test(1:dlin) = x_test(:,j);
    cnt = 0;
    for row = 1:dlin
        for column = row:dlin
            out_test(dlin+1+cnt) = x_test(row,j)*x_test(column,j);
            cnt = cnt + 1;
        end
    end
    cnt = 0;
    for row = 1:dlin
        for column = row:dlin
            for span = column:dlin
                out_test(dlin+dnonlin1+1+cnt) = x_test(row,j)*x_test(column,j)*x_test(span,j);
                cnt = cnt + 1;
            end
        end
    end
    para_test = out_test + gamma*epsilon;
    O2 = [1;para_test];
       if j<=skip-1
        for s = 0:k-1
            if s==0
                x_test(1:d,j+1) = x_test(1:d,j) + W_out*O2;
            else
                x_test(s*d+1:(s+1)*d,j+1) = x(1:d,warmtrain_pts+j-s*skip);
            end
        end
    end
    if j>=skip && j<=2*skip-1
        for s = 0:k-1
            if s==0
                x_test(1:d,j+1) = x_test(1:d,j) + W_out*O2;
            elseif s==1
                x_test(s*d+1:(s+1)*d,j+1) = x_test(1:d,j-s*skip+1);
            else
                x_test(s*d+1:(s+1)*d,j+1) = x(1:d,warmtrain_pts+j-s*skip);
            end
        end
    end
    if j>=2*skip && j<=3*skip-1
        for s = 0:k-1
            if s==0
                x_test(1:d,j+1) = x_test(1:d,j) + W_out*O2;
            elseif s==1 
                x_test(s*d+1:(s+1)*d,j+1) = x_test(1:d,j-s*skip+1);
            elseif s==2
                x_test(s*d+1:(s+1)*d,j+1) = x_test(1:d,j-s*skip+1);
            else
                x_test(s*d+1:(s+1)*d,j+1) = x(1:d,warmtrain_pts+j-s*skip);
            end
        end
    end
    if j>=3*skip
        for s=0:k-1
            if s==0
                x_test(1:d,j+1) = x_test(1:d,j) + W_out*O2;
            else
                x_test(s*d+1:(s+1)*d,j+1) = x_test(1:d,j-s*skip+1);
            end
        end
    end
end



subplot(3,1,1)
plot(t_eval(warmtrain_pts:warmtrain_pts+plottime_pts-1)-warmup,xx(1:plottime_pts,1),'linewidth',1.5)
hold on
plot(t_eval(warmtrain_pts:warmtrain_pts+plottime_pts-1)-warmup,x_test(1,1:plottime_pts),'linewidth',1.5)
set(gca,'linewidth',1.5)
set(gca,'fontsize',19)
set(gca,'Fontname','Times new roman')
xticklabels([]);
ylabel('$$u_1$$','Interpreter','latex','Fontname','Times new roman','FontSize',22)
xlim([200,300])


subplot(3,1,2)
plot(t_eval(warmtrain_pts:warmtrain_pts+plottime_pts-1)-warmup,xx(1:plottime_pts,2),'linewidth',1.5)
hold on
plot(t_eval(warmtrain_pts:warmtrain_pts+plottime_pts-1)-warmup,x_test(2,1:plottime_pts),'linewidth',1.5)
set(gca,'linewidth',1.5)
set(gca,'fontsize',19)
set(gca,'Fontname','Times new roman')
xticklabels([]);
ylabel('$$v_1$$','Interpreter','latex','Fontname','Times new roman','FontSize',22)
xlim([200,300])

subplot(3,1,3)
plot(t_eval(warmtrain_pts:warmtrain_pts+plottime_pts-1)-warmup,xx(1:plottime_pts,3),'linewidth',1.5)
hold on
plot(t_eval(warmtrain_pts:warmtrain_pts+plottime_pts-1)-warmup,x_test(3,1:plottime_pts),'linewidth',1.5)
set(gca,'linewidth',1.5)
set(gca,'fontsize',19)
set(gca,'Fontname','Times new roman')
xlabel('$$time$$','Interpreter','latex','Fontname','Times new roman','FontSize',22)
ylabel('$$s_1$$','Interpreter','latex','Fontname','Times new roman','FontSize',22)
xlim([200,300])



plot(xx(1000:plottime_pts,1),xx(1000:plottime_pts,2),'linewidth',1.5)
hold on
plot(x_test(1,1000:plottime_pts),x_test(2,1000:plottime_pts),'linewidth',1.5)
set(gca,'linewidth',1.5)
set(gca,'fontsize',22)
set(gca,'Fontname','Times new roman')
xlabel('$$u_1$$','Interpreter','latex','Fontname','Times new roman','FontSize',28)
ylabel('$$v_1$$','Interpreter','latex','Fontname','Times new roman','FontSize',28)
xlim([-2,1])


%% non-training parameter
% predict
epsilon = 1.05;
ii = 5;
xx = U((ii-1)*d+1:ii*d,:);
out_test = ones(dtot,1);
x_test = zeros(dlin,testtime_pts);
x = zeros(dlin,maxtime_pts);
for delay = 1:k
    for j = delay:maxtime_pts
        if j-(delay-1)*skip<=0
            x((delay-1)*d+1:delay*d,j) = zeros(d,1);
        else
            x((delay-1)*d+1:delay*d,j) = xx(:,j-(delay-1)*skip);
        end
    end
end
x_test(:,1) = x(:,warmtrain_pts); % 线性特征向量的初值

for j = 1:testtime_pts
    out_test(1:dlin) = x_test(:,j);
    cnt = 0;
    for row = 1:dlin
        for column = row:dlin
            out_test(dlin+1+cnt) = x_test(row,j)*x_test(column,j);
            cnt = cnt + 1;
        end
    end
    cnt = 0;
    for row = 1:dlin
        for column = row:dlin
            for span = column:dlin
                out_test(dlin+dnonlin1+1+cnt) = x_test(row,j)*x_test(column,j)*x_test(span,j);
                cnt = cnt + 1;
            end
        end
    end
    para_test = out_test + gamma*epsilon;
    O2 = [1;para_test];
       if j<=skip-1
        for s = 0:k-1
            if s==0
                x_test(1:d,j+1) = x_test(1:d,j) + W_out*O2;
            else
                x_test(s*d+1:(s+1)*d,j+1) = x(1:d,warmtrain_pts+j-s*skip);
            end
        end
    end
    if j>=skip && j<=2*skip-1
        for s = 0:k-1
            if s==0
                x_test(1:d,j+1) = x_test(1:d,j) + W_out*O2;
            elseif s==1
                x_test(s*d+1:(s+1)*d,j+1) = x_test(1:d,j-s*skip+1);
            else
                x_test(s*d+1:(s+1)*d,j+1) = x(1:d,warmtrain_pts+j-s*skip);
            end
        end
    end
    if j>=2*skip && j<=3*skip-1
        for s = 0:k-1
            if s==0
                x_test(1:d,j+1) = x_test(1:d,j) + W_out*O2;
            elseif s==1 
                x_test(s*d+1:(s+1)*d,j+1) = x_test(1:d,j-s*skip+1);
            elseif s==2
                x_test(s*d+1:(s+1)*d,j+1) = x_test(1:d,j-s*skip+1);
            else
                x_test(s*d+1:(s+1)*d,j+1) = x(1:d,warmtrain_pts+j-s*skip);
            end
        end
    end
    if j>=3*skip
        for s=0:k-1
            if s==0
                x_test(1:d,j+1) = x_test(1:d,j) + W_out*O2;
            else
                x_test(s*d+1:(s+1)*d,j+1) = x_test(1:d,j-s*skip+1);
            end
        end
    end
end



subplot(3,1,1)
plot(t_eval(warmtrain_pts:warmtrain_pts+plottime_pts-1)-warmup,xx(1:plottime_pts,1),'linewidth',1.5)
hold on
plot(t_eval(warmtrain_pts:warmtrain_pts+plottime_pts-1)-warmup,x_test(1,1:plottime_pts),'linewidth',1.5)
set(gca,'linewidth',1.5)
set(gca,'fontsize',19)
set(gca,'Fontname','Times new roman')
xticklabels([]);
ylabel('$$u_1$$','Interpreter','latex','Fontname','Times new roman','FontSize',22)
xlim([200,300])


subplot(3,1,2)
plot(t_eval(warmtrain_pts:warmtrain_pts+plottime_pts-1)-warmup,xx(1:plottime_pts,2),'linewidth',1.5)
hold on
plot(t_eval(warmtrain_pts:warmtrain_pts+plottime_pts-1)-warmup,x_test(2,1:plottime_pts),'linewidth',1.5)
set(gca,'linewidth',1.5)
set(gca,'fontsize',19)
set(gca,'Fontname','Times new roman')
xticklabels([]);
ylabel('$$v_1$$','Interpreter','latex','Fontname','Times new roman','FontSize',22)
xlim([200,300])

subplot(3,1,3)
plot(t_eval(warmtrain_pts:warmtrain_pts+plottime_pts-1)-warmup,xx(1:plottime_pts,3),'linewidth',1.5)
hold on
plot(t_eval(warmtrain_pts:warmtrain_pts+plottime_pts-1)-warmup,x_test(3,1:plottime_pts),'linewidth',1.5)
set(gca,'linewidth',1.5)
set(gca,'fontsize',19)
set(gca,'Fontname','Times new roman')
xlabel('$$time$$','Interpreter','latex','Fontname','Times new roman','FontSize',22)
ylabel('$$s_1$$','Interpreter','latex','Fontname','Times new roman','FontSize',22)
xlim([200,300])



plot(xx(1000:plottime_pts,1),xx(1000:plottime_pts,2),'linewidth',1.5)
hold on
plot(x_test(1,1000:plottime_pts),x_test(2,1000:plottime_pts),'linewidth',1.5)
set(gca,'linewidth',1.5)
set(gca,'fontsize',22)
set(gca,'Fontname','Times new roman')
xlabel('$$u_1$$','Interpreter','latex','Fontname','Times new roman','FontSize',28)
ylabel('$$v_1$$','Interpreter','latex','Fontname','Times new roman','FontSize',28)
xlim([-2,1])

