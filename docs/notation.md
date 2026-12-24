# Notation

This note matches the symbols used in the code. Labels `ARMA-GARCH-N` and `ARMA-GARCH-t` denote an AR(1) mean with a GARCH(1,1) variance, not an ARMA mean.

## Common objects

| Symbol | Meaning |
| --- | --- |
| \(t\) | Trading day |
| \(Y_t\) | S&P 500 simple return, in percent |
| \(c\) | Intercept in the ARMA and AR–GARCH mean equations |
| \(\varphi\) | AR coefficient |
| \(\theta\) | MA coefficient in the ARMA models |
| \(W_t\) | Mean-equation innovation |
| \(\nu\) | Student-\(t\) degrees of freedom, \(\nu > 2\) |

## ARMA-N and ARMA-t

\[
Y_t = c + \varphi Y_{t-1} + W_t + \theta W_{t-1}.
\]

ARMA-N uses \(W_t \sim \mathcal{N}(0,\sigma^2)\). ARMA-t uses a scaled Student-\(t\) innovation with scale \(s\).

## ARMA-GARCH-N and ARMA-GARCH-t

\[
\begin{aligned}
Y_t &= c + \varphi Y_{t-1} + W_t, \\
W_t &= \sigma_t Z_t, \\
\sigma_t^2 &= \omega + \alpha W_{t-1}^2 + \beta \sigma_{t-1}^2.
\end{aligned}
\]

\(Z_t\) is standard normal or unit-variance Student-\(t\). Here \(\beta\) is the GARCH persistence coefficient.

## EVT (McNeil–Frey)

A Gaussian AR(1)–GARCH(1,1) filter produces standardized residuals \(\hat Z_t = \hat W_t / \hat\sigma_t\). Excesses of the standardized loss \(-\hat Z_t\) above a high threshold \(u\) are fitted with a GPD\((\xi, \beta)\). In this model \(\beta\) is the GPD scale, not the GARCH coefficient. The 1% VaR is

\[
\hat q_{t+1} = \hat\mu_{t+1} + \hat\sigma_{t+1}\,\hat z_{0.01}.
\]

## AR-SD-t

\[
\begin{aligned}
Y_t &= \varphi_{0,t} + \varphi_{1,t} Y_{t-1} + \sigma_t W_t, \qquad W_t \sim t_\nu, \\
\varphi_{0,t+1} &= \varphi_{0,t} + \kappa_\varphi\, w_t\, (\sigma_t W_t), \\
\varphi_{1,t+1} &= \varphi_{1,t} + \kappa_\varphi\, w_t\, (\sigma_t W_t)\, Y_{t-1}, \\
\log(\sigma_{t+1}) &= \log(\sigma_t) + \tfrac12 \kappa_\sigma (w_t \zeta_t^2 - 1),
\end{aligned}
\]

with \(\zeta_t = W_t\), \(\eta = 1/\nu\), and the Student-\(t\) score weight used in `models/score_driven.py`:

\[
w_t = \frac{1+\eta}{1 - 2\eta + \eta\,\zeta_t^2}.
\]

Large standardized shocks receive a smaller weight, so one crash day moves the filter less than a Gaussian score would.
