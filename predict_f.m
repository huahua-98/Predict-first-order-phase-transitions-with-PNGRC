clc,clear
U = importdata('data.mat');
load('W_out1.mat');
dt = 0.01;
shuntai = 300;
testtime = 500; 
warmup_pts=round(warmup/dt);
traintime_pts=round(traintime/dt);
warmtrain_pts=warmup_pts+traintime_pts;
shuntai_pts = round(shuntai/dt);
testtime_pts=round(testtime/dt);
plottime_pts=round(plottime/dt);

d = 6; 
k = 4; 
skip = 4;
dlin = k*d; 
dnonlin1 = fix(dlin*(dlin+1)/2);
dnonlin2 = fix(dlin*(dlin+1)*(dlin+2)/6); 
dtot = dlin + dnonlin1 + dnonlin2; 
dtot1 = dtot+1;

epsilonn = 0.5:0.02:2;
AA = zeros(length(epsilonn),1);
jj = 1;
epsilon = epsilonn(jj);

ii = 1;
xx = U((ii-1)*d+1:ii*d,:);
out_test = ones(dtot,1);
x_test = zeros(dlin,testtime_pts);
x = zeros(dlin,warmtrain_pts);
for delay = 1:k
    for j = delay:warmtrain_pts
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

x_test= x_test(:,shuntai_pts:testtime_pts);
S = x_test(1:3:6,:);
AA(jj) = mean(max(S') - min(S'));

for jj = 2:length(epsilonn)
    tic
    epsilon = epsilonn(jj);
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
    toc
    x_test= x_test(:,shuntai_pts:testtime_pts);
    S = x_test(1:3:6,:);
    AA(jj) = mean(max(S') - min(S'));
end




