clc,clear
a = 0.85;
r = 0.1;
alpha = 2;
dt = 0.01;
dd = 0:0.02:2;
AA = zeros(length(dd),1);
t0 = 8*10^4;
t1 = 20*10^4;
steps = t0 + t1;
U = [];
d = 0;
fun = @(x)[(x(1) - x(1)^3/3 - x(2) + d*(x(6) - x(1)))/r;
    x(1) + a;
    alpha*(-x(3) + x(1));
    (x(4) - x(4)^3/3 - x(5) + d*(x(3) - x(4)))/r;
    x(4) + a;
    alpha*(-x(6) + x(4))];

x0 = -1 + 2*rand(6,1);
xx = zeros(steps + 1,6);
xx(1,:) = x0;
for i = 1:steps
    K1 = fun(x0);
    K2 = fun(x0 + 0.5*K1*dt);
    K3 = fun(x0 + 0.5*K2*dt);
    K4 = fun(x0 + K3*dt);
    x0 = x0 + (K1 + 2*K2 + 2*K3 + K4)*dt/6;
    xx(i+1,:) = x0;
end

x = xx(t0+2:end,1:3:6);
AA(1) = mean(max(x) - min(x));

for j = 2:length(dd)
    tic
    d = dd(j);
    x0 = xx(end,:)';
    fun = @(x)[(x(1) - x(1)^3/3 - x(2) + d*(x(6) - x(1)))/r;
        x(1) + a;
        alpha*(-x(3) + x(1));
        (x(4) - x(4)^3/3 - x(5) + d*(x(3) - x(4)))/r;
        x(4) + a;
        alpha*(-x(6) + x(4))];

    for i = 1:steps
        K1 = fun(x0);
        K2 = fun(x0 + 0.5*K1*dt);
        K3 = fun(x0 + 0.5*K2*dt);
        K4 = fun(x0 + K3*dt);
        x0 = x0 + (K1 + 2*K2 + 2*K3 + K4)*dt/6;
        xx(i+1,:) = x0;
    end
    u = xx(t0+2:end,:);
    x = xx(t0+2:end,1:3:6);
    AA(j) = mean(max(x) - min(x));

%     % 0.8 0.82 0.84 0.86 0.88 0.9 0.92 0.94    'data.mat'  dt = 0.01;
    if j==41 || j==42 || j==43 || j==44 || j==45 || j==46 || j==47 || j==48
        U = [U;u'];
    end
    toc
end

save 'data.mat' U





