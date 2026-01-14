
%%                        LQG for inverted pendulum
clear; clc; close all;

%% ---------------------- USER ENTRIES (EDIT THESE) -----------------------
% Lab 3 physical parameters (replace with your values)
M   = 1.0;        % cart mass [kg]
m   = 0.40;        % pendulum mass [kg]
ell = 0.30;        % pendulum length pivot->CoM [m]
g   = 9.81;        % gravity [m/s^2]

% Lab 4 LQR weights (DISCRETE-TIME design will be used)
Q_lqr = diag([10, 1, 150, 5]);   % replace with your Lab 4 Q
R_lqr = 0.10;                    % replace with your Lab 4 R (scalar)

% Lab 5 noise covariances (DISCRETE-TIME)
Vd = diag([1e-6, 1e-5, 1e-6, 1e-5]);  % process noise; replace with your Lab 5 Vd (4x4)
Vn = 1e-4;                             % measurement noise variance; replace with your Lab 5 Vn (scalar)

% Sampling / simulation
Ts          = 0.01;      % controller sample time [s]
T_end       = 10;        % simulation length [s]
u_max       = 30;        % actuator saturation [N]
theta0_deg  = 10;        % initial angle [deg]
USE_NONLINEAR = false;   % true => run nonlinear plant (see function at end)
USE_ODE45     = false;   % if true with nonlinear, uses ode45 instead of Euler
rng(1);                  % repeatable noise
%% ------------------------------------------------------------------------

%% [1] Linearize upright (theta=0), states: [x; xdot; theta; thetadot]
A = [ 0      1                0                      0;
      0      0        (m*g)/M                      0;
      0      0                0                      1;
      0      0  (g*(M+m))/(ell*M)                  0 ];
B = [0; 1/M; 0; 1/(ell*M)];
C = [1 0 0 0];  D = 0;

disp('--- Linearized model (upright) ---');
disp('A ='); disp(A);
disp('B ='); disp(B);

%% [2] Controllability
Co = ctrb(A,B);
rankCo = rank(Co);
fprintf('Controllability rank = %d (nx = %d)\n', rankCo, size(A,1));
if rankCo == size(A,1)
    disp('=> System is controllable (OK for LQR).');
else
    warning('=> System NOT fully controllable. Check parameters/linearization.');
end

%% [3] Discretize (controller runs in discrete time)
sysd = c2d(ss(A,B,C,D), Ts, 'zoh');
Ad = sysd.A; Bd = sysd.B; Cd = sysd.C; Dd = sysd.D;

%% [4] LQR (Lab 4) — Discrete-time design
K = dlqr(Ad, Bd, Q_lqr, R_lqr);
eig_cl = eig(Ad - Bd*K);

disp('--- LQR design (discrete-time) ---');
disp('Q (Lab 4) ='); disp(Q_lqr);
disp('R (Lab 4) ='); disp(R_lqr);
disp('K ='); disp(K);
disp('eig(Ad - Bd*K) ='); disp(eig_cl);
if all(abs(eig_cl) < 1)
    disp('=> LQR closed-loop is asymptotically stable (all |lambda|<1).');
else
    warning('=> LQR closed-loop NOT stable in discrete time — retune Q/R.');
end

%% [5] Kalman filter (Lab 5) — Discrete-time steady-state
L = dlqe(Ad, eye(size(Ad)), Cd, Vd, Vn);
eig_obs = eig(Ad - L*Cd);

disp('--- Kalman filter (discrete-time steady-state) ---');
disp('Vd (Lab 5) ='); disp(Vd);
disp('Vn (Lab 5) ='); disp(Vn);
disp('Kalman gain L ='); disp(L);
disp('eig(Ad - L*Cd) ='); disp(eig_obs);
if all(abs(eig_obs) < 1)
    disp('=> Estimator error dynamics are stable (|lambda|<1).');
else
    warning('=> Estimator NOT stable — check detectability / Vd,Vn.');
end

%% [6] LQG simulation setup
nx = size(Ad,1); ny = size(Cd,1);
N  = round(T_end/Ts);
t  = (0:N)*Ts;

x      = [0; 0; deg2rad(theta0_deg); 0];  % true state
x_hat  = zeros(nx,1);                      % estimator state
u      = 0;

Xlog   = zeros(nx,N+1); Xlog(:,1)   = x;
Xhat   = zeros(nx,N+1); Xhat(:,1)   = x_hat;
Ylog   = zeros(ny,N+1); Ylog(:,1)   = Cd*x;
Ulog   = zeros(1,N+1);  Ulog(1)     = u;

%% [7] Simulate
for k = 1:N
    % measurement
    v_k = sqrt(Vn) * randn(ny,1);
    y_k = Cd*x + v_k;

    % control (output-feedback)
    u = -K * x_hat;
    u = max(-u_max, min(u_max, u));  % saturation

    % plant update
    if ~USE_NONLINEAR
        % linear plant with small process noise
        w_k = mvnrnd(zeros(nx,1), Vd)';    % w ~ N(0,Vd)
        x = Ad*x + Bd*u + w_k;
    else
        if USE_ODE45
            % Accurate nonlinear step via ODE45
            x = step_nonlinear_ode45(x, u, Ts, M, m, ell, g);
        else
            % Fast Euler step (small Ts recommended)
            x = pend_nonlin_step(x, u, Ts, M, m, ell, g);
        end
    end

    % estimator (innovation form)
    innov = y_k - Cd*x_hat;
    x_hat = Ad*x_hat + Bd*u + L*innov;

    % log
    Xlog(:,k+1)  = x;
    Xhat(:,k+1)  = x_hat;
    Ylog(:,k+1)  = y_k;
    Ulog(k+1)    = u;
end

%% [8] Plots required by TA
figure('Name','States (true vs estimate)');
subplot(5,1,1); plot(t,Xlog(1,:),'LineWidth',1.2); hold on; plot(t,Xhat(1,:),'--','LineWidth',1.2);
ylabel('x [m]'); grid on; legend('true','est'); title('Cart position');

subplot(5,1,2); plot(t,Xlog(2,:),'LineWidth',1.2); hold on; plot(t,Xhat(2,:),'--','LineWidth',1.2);
ylabel('xdot [m/s]'); grid on; legend('true','est'); title('Cart velocity');

subplot(5,1,3); plot(t,rad2deg(Xlog(3,:)),'LineWidth',1.2); hold on; plot(t,rad2deg(Xhat(3,:)),'--','LineWidth',1.2);
ylabel('\theta [deg]'); grid on; legend('true','est'); title('Angle');

subplot(5,1,4); plot(t,Xlog(4,:),'LineWidth',1.2); hold on; plot(t,Xhat(4,:),'--','LineWidth',1.2);
ylabel('\theta_{dot} [rad/s]'); grid on; legend('true','est'); title('Angular velocity');

subplot(5,1,5); plot(t,Ulog,'LineWidth',1.2);
ylabel('u [N]'); xlabel('time [s]'); grid on; title('Control input');

disp('--- Done. Plots generated. ---');

%% ====================== Helper functions (nonlinear) =====================%% 
function x_next = pend_nonlin_step(x, u, Ts, M, m, ell, g)
% Nonlinear cart–pendulum Euler step (small Ts recommended).
% States: [x; xdot; theta; thetadot], theta=0 at upright.
    X  = x(1); Xd = x(2); th = x(3); thd = x(4); %#ok<NASGU>
    s = sin(th); c = cos(th);
    denom = M + m*(1 - c^2);
    xdd   = (u + m*ell*s*(thd^2) - m*g*s*c) / denom;
    thdd  = (g*s - c*xdd) / ell;
    % CORRECT derivative vector (IMPORTANT):
    x_next = x + Ts * [Xd; xdd; thd; thdd];
end

function x_next = step_nonlinear_ode45(x, u, Ts, M, m, ell, g)
% One step of nonlinear dynamics using ode45 for accuracy.
    f = @(t,xx) cart_pend_dyn(xx, u, M, m, ell, g);
    [~,Xtraj] = ode45(f, [0 Ts], x);
    x_next = Xtraj(end,:).';
end

function xdot = cart_pend_dyn(x, u, M, m, ell, g)
% Continuous-time nonlinear dynamics of inverted pendulum on a cart.
% States: x = [x; xdot; theta; thetadot], theta=0 at upright.
    X  = x(1); Xd = x(2); th = x(3); thd = x(4); %#ok<NASGU>
    s = sin(th); c = cos(th);
    denom = M + m*(1 - c^2);
    xdd   = (u + m*ell*s*(thd^2) - m*g*s*c) / denom;
    thdd  = (g*s - c*xdd) / ell;
    xdot  = [Xd; xdd; thd; thdd];
end
